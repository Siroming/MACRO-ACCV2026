# Copyright (c) 2026 Yiming Chen (MACRO contributions).
# See LICENSE.txt and NOTICE.txt for terms and third-party notices.

# MACRO contribution notes
# MACRO training/evaluation extensions: multi-entry target construction,
# mixed-dataset sampling, distributed training, refinement integration,
# and body/hand/face metrics on the inherited training pipeline.
# Existing upstream attribution and license notices are retained below.

# Multi-HMR
# Copyright (c) 2024-present NAVER Corp.
# CC BY-NC-SA 4.0 license

import os
import sys
import platform
import subprocess
import datetime
import glob
import random

# Add project root to sys.path so we can import datasets, core, utils, etc.
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ["PYOPENGL_PLATFORM"] = "egl"

from argparse import ArgumentParser
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from scripts.checkpoints import (
    checkpoint_state, load_model_state, normalized_state_dict,
    unwrap_model, validate_checkpoint_config, finetune_state_options, checkpoint_config,
)
from torch.utils.data.distributed import DistributedSampler
from datasets.bedlam import BEDLAM
from datasets.ehf import EHF
from datasets.threedpw import THREEDPW
from datasets.AGORA import AGORA
from datasets.cuffs import CUFFS
from datasets.mixed_dataset import MixedDataset
from core.model import Model
from torch.utils.data import DataLoader, Sampler
from tqdm import tqdm

import time
import numpy as np
import smplx
from utils import perspective_projection, log_depth, focal_length_normalization, render_meshes, denormalize_rgb, SMPLX_DIR, SMPL_DIR, AverageMeter, compute_prf1, match_2d_greedy, SMPLX2SMPL_REGRESSOR
from smplx.joint_names import JOINT_NAMES
import roma
from torch.utils.tensorboard import SummaryWriter
from core.loss import Loss
from PIL import Image
import pickle
import math
import yaml
import logging


# Setup logger
logger = logging.getLogger('multihmr')
logger.setLevel(logging.INFO)
if not logger.handlers:
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    logger.addHandler(stream_handler)


def set_random_seed(seed, deterministic=False):
    """Set random seed for python / numpy / torch.

    In DDP, this function is called once per rank with a rank-shifted seed so
    runs are reproducible while still avoiding identical random streams across
    ranks.
    """
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        # Configure deterministic execution when enabled.

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass


def seed_worker(worker_id):
    """Seed dataloader workers deterministically."""
    # torch.initial_seed already includes dataloader generator + worker offset.
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class DistributedEvalSampler(Sampler):
    """Shard evaluation samples across ranks without padding duplicate images."""

    def __init__(self, dataset, num_replicas=None, rank=None):
        if num_replicas is None:
            num_replicas = dist.get_world_size() if dist.is_initialized() else 1
        if rank is None:
            rank = dist.get_rank() if dist.is_initialized() else 0
        self.dataset = dataset
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        if self.num_replicas <= 0:
            raise ValueError(f"num_replicas must be positive, got {self.num_replicas}")
        if self.rank < 0 or self.rank >= self.num_replicas:
            raise ValueError(f"rank must be in [0, {self.num_replicas}), got {self.rank}")

    def __iter__(self):
        return iter(range(self.rank, len(self.dataset), self.num_replicas))

    def __len__(self):
        n = len(self.dataset)
        if n <= self.rank:
            return 0
        return (n - self.rank + self.num_replicas - 1) // self.num_replicas


DATASET_REGISTRY = {
    'BEDLAM': BEDLAM,
    'AGORA': AGORA,
    'CUFFS': CUFFS,
    'THREEDPW': THREEDPW,
    'EHF': EHF,
}


def safe_collate_fn(x, *args, **kwargs):
    """Collate mixed-dataset samples with per-person annotations.

    Collect the union of ndarray annotation keys and zero-fill missing values.
    Preserve direct-mesh supervision flags for ground-truth preparation.
    """
    y = {}
    bs = len(x)

    img_array = torch.from_numpy(np.stack([x[i][0] for i in range(bs)])).float()
    y['imagename'] = np.stack([x[i][1]['imagename'] for i in range(bs)])
    y['K'] = torch.from_numpy(np.stack([x[i][1]['K'] for i in range(bs)])).float()

    n_humans = np.stack([len(x[i][1]['humans']) for i in range(bs)])
    y['n_humans'] = torch.from_numpy(n_humans).float()
    max_persons = int(max(n_humans)) if bs > 0 else 0

    l_valid_humans = []
    for i in range(bs):
        cur_n = len(x[i][1]['humans'])
        valid_humans = np.concatenate([np.ones(cur_n), np.zeros(max_persons - cur_n)])
        l_valid_humans.append(valid_humans)
    y['valid_humans'] = torch.from_numpy(np.stack(l_valid_humans)).float()

    key2shape = {}
    for i in range(bs):
        for human in x[i][1]['humans']:
            for key, value in human.items():
                if isinstance(value, np.ndarray):
                    key2shape.setdefault(key, value.shape)

    for key, shape in key2shape.items():
        tensor = np.zeros((bs, max_persons, *shape), dtype=np.float32)
        for i in range(bs):
            for h, human in enumerate(x[i][1]['humans']):
                if key in human:
                    tensor[i, h] = human[key]
        y[key] = torch.from_numpy(tensor).float()

    # Preserve direct-mesh supervision flags before zero-filling annotations.

    

    has_direct_mesh = np.zeros((bs, max_persons), dtype=np.float32)
    for i in range(bs):
        for h, human in enumerate(x[i][1]['humans']):
            if 'verts' in human and 'joints' in human:
                has_direct_mesh[i, h] = 1.0
    y['has_direct_mesh'] = torch.from_numpy(has_direct_mesh).float()

    return img_array, y


def summarize_tensor(tensor, max_items=3):
    """Return a compact, CPU-backed tensor summary for logging."""
    if not isinstance(tensor, torch.Tensor):
        return tensor

    shape = tuple(tensor.shape)
    summary = f"shape={shape}, dtype={tensor.dtype}, device={tensor.device}"
    if tensor.numel() == 0:
        return f"Tensor({summary}, sample=[])"

    sample = tensor.detach()
    if sample.ndim == 0:
        sample = sample.reshape(1)
    else:
        sample = sample[:max_items]
    sample = sample.cpu().tolist()
    return f"Tensor({summary}, sample={sample})"


def get_git_hash():
    """Get current git hash."""
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], 
                                       cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                       stderr=subprocess.DEVNULL).decode('ascii').strip()[:7]
    except:
        return 'unknown'


def collect_env_info():
    """Collect environment information similar to MMDetection."""
    env_info = {}
    env_info['sys.platform'] = sys.platform
    env_info['Python'] = sys.version.replace('\n', '')
    env_info['CUDA available'] = torch.cuda.is_available()

    if torch.cuda.is_available():
        env_info['GPU 0'] = torch.cuda.get_device_name(0)
        env_info['CUDA_HOME'] = os.environ.get('CUDA_HOME', 'Not found')
        env_info['NVCC'] = 'Not found'
        try:
            nvcc = subprocess.check_output(['nvcc', '--version'], stderr=subprocess.DEVNULL).decode().strip()
            env_info['NVCC'] = nvcc.split('\n')[-1] if nvcc else 'Not found'
        except:
            pass
        env_info['GCC'] = 'Not found'
        try:
            gcc = subprocess.check_output(['gcc', '--version'], stderr=subprocess.DEVNULL).decode().strip()
            env_info['GCC'] = gcc.split('\n')[0] if gcc else 'Not found'
        except:
            pass

    env_info['PyTorch'] = torch.__version__
    env_info['PyTorch compiling details'] = torch.__config__.show()
    env_info['OpenCV'] = 'Not found'
    try:
        import cv2
        env_info['OpenCV'] = cv2.__version__
    except:
        pass

    env_info['Git hash'] = get_git_hash()

    return env_info


def format_env_info(env_info):
    """Format environment info for logging."""
    lines = []
    lines.append('------------------------------------------------------------')
    lines.append('Environment info:')
    lines.append('------------------------------------------------------------')
    for key, val in env_info.items():
        if key == 'PyTorch compiling details':
            lines.append(f'{key}: {val}')
        else:
            lines.append(f'{key}: {val}')
    lines.append('------------------------------------------------------------')
    return '\n'.join(lines)


def setup_distributed(args=None):
    """Initialize distributed training environment."""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ['LOCAL_RANK'])
    elif 'SLURM_PROCID' in os.environ:
        rank = int(os.environ['SLURM_PROCID'])
        world_size = int(os.environ['SLURM_NTASKS'])
        local_rank = int(os.environ['SLURM_LOCALID'])
    else:
        rank = -1
        world_size = -1
        local_rank = -1

    if rank >= 0:
        timeout_minutes = int(getattr(args, 'dist_timeout_min', 120))
        os.environ.setdefault('NCCL_TIMEOUT', str(timeout_minutes * 60))
        os.environ.setdefault('NCCL_BLOCKING_WAIT', '1')
        os.environ.setdefault('NCCL_ASYNC_ERROR_HANDLING', '1')

        dist.init_process_group(
            backend='nccl',
            init_method='env://',
            timeout=datetime.timedelta(minutes=timeout_minutes)
        )
        torch.cuda.set_device(local_rank)

        if is_main_process(rank):
            print(f"NCCL timeout set to {timeout_minutes} minutes")

    return rank, world_size, local_rank


def is_main_process(rank):
    """Check if current process is the main process (rank 0)."""
    return rank in (-1, 0)


def cleanup_distributed():
    """Cleanup distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


def ensure_list(value):
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def resolve_dataset_class(name):
    key = str(name).strip().upper()
    if key not in DATASET_REGISTRY:
        available = ", ".join(sorted(DATASET_REGISTRY.keys()))
        raise KeyError(f"Unknown dataset '{name}'. Available datasets: {available}")
    return DATASET_REGISTRY[key]


def normalize_sequence_arg(raw_value, target_len, name, cast_fn=None, allow_broadcast=False):
    values = ensure_list(raw_value)
    if cast_fn is not None:
        values = [cast_fn(v) for v in values]

    if len(values) == target_len:
        return values
    if len(values) == 1 and allow_broadcast:
        return values * target_len

    raise ValueError(
        f"{name} expects {target_len} value(s) to match train_data, got {len(values)}: {values}"
    )


def get_train_dataset_spec(args):
    train_data = [str(v) for v in ensure_list(args.train_data)]
    if len(train_data) == 0:
        raise ValueError("train_data must contain at least one dataset name")

    train_split = normalize_sequence_arg(args.train_split, len(train_data), 'train_split', str, allow_broadcast=False)
    train_n = normalize_sequence_arg(args.train_n, len(train_data), 'train_n', int, allow_broadcast=True)
    train_subsample = normalize_sequence_arg(
        args.train_subsample, len(train_data), 'train_subsample', int, allow_broadcast=True
    )
    train_mix_ratio = normalize_sequence_arg(
        getattr(args, 'train_mix_ratio', 1.0), len(train_data), 'train_mix_ratio', float, allow_broadcast=True
    )

    if any(v <= 0 for v in train_mix_ratio):
        raise ValueError(f"train_mix_ratio values must be > 0, got {train_mix_ratio}")
    if any(v <= 0 for v in train_subsample):
        raise ValueError(f"train_subsample values must be > 0, got {train_subsample}")

    return train_data, train_split, train_n, train_subsample, train_mix_ratio


def build_single_dataset(dataset_name, split, training, img_size, subsample, n, args, n_iter=None):
    dataset_cls = resolve_dataset_class(dataset_name)
    if dataset_cls is AGORA and split == 'test' and not training:
        raise ValueError("Use AGORA val for local evaluation. AGORA test has no public ground truth.")
    kwargs = {
        'split': split,
        'training': int(training),
        'img_size': img_size,
        'subsample': subsample,
        'n': n,
    }
    if training:
        kwargs.update(
            {
                'n_iter': n_iter,
                'extension': args.extension,
                'res': args.res,
                'crops': args.crops,
                'flip': args.flip,
                'multi_entry_detection': getattr(args, 'multi_entry_detection', 0),
            }
        )
    return dataset_cls(**kwargs)


def build_train_dataset(args, effective_world_size, rank=0):
    train_data, train_split, train_n, train_subsample, train_mix_ratio = get_train_dataset_spec(args)
    total_samples = int(args.batch_size * args.n_iters_per_epoch * effective_world_size)

    if len(train_data) == 1:
        return build_single_dataset(
            dataset_name=train_data[0],
            split=train_split[0],
            training=True,
            img_size=args.img_size,
            subsample=train_subsample[0],
            n=train_n[0],
            args=args,
            n_iter=total_samples,
        )

    datasets = []
    local_total_samples = int(args.batch_size * args.n_iters_per_epoch)
    for dataset_name, split, subsample, n in zip(train_data, train_split, train_subsample, train_n):
        datasets.append(
            build_single_dataset(
                dataset_name=dataset_name,
                split=split,
                training=True,
                img_size=args.img_size,
                subsample=subsample,
                n=n,
                args=args,
                n_iter=local_total_samples,
            )
        )

    return MixedDataset(
        datasets=datasets,
        sampling_weights=train_mix_ratio,
        n_iter=local_total_samples,
        training=True,
        seed=int(getattr(args, 'train_mix_seed', 0)) + int(max(rank, 0)) * 100003,
        batch_size=int(args.batch_size),
        homogeneous_batches=True,
        report_count_scale=effective_world_size,
    )

class Trainer(object):
    def __init__(self, model, loss, optimizer, scheduler, device, args, best_val=1e5, rank=-1):
        self.model = model
        self.loss = loss
        self.device = device
        self.args = args
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.scaler = torch.cuda.amp.GradScaler(
            enabled=bool(getattr(self.args, 'amp', 0)) and torch.cuda.is_available(),
            init_scale=float(getattr(self.args, 'amp_init_scale', 65536.0)),
            growth_interval=int(getattr(self.args, 'amp_growth_interval', 2000)),
        )
        self.best_val = best_val
        self.current_epoch = 0
        self.current_iter = 0
        self.rank = rank
        self.is_main = is_main_process(rank)
        self.best_pve = float(best_val)
        self.best_agora_nmve = float('inf')
        self.best_metrics = {}
        self.best_overall_score = float('inf')
        self.best_overall_metrics = {}
        self.overall_metric_references = {}
        self.early_stop_patience = max(0, int(getattr(self.args, 'early_stop_patience', 0)))
        self.early_stop_min_delta = max(0.0, float(getattr(self.args, 'early_stop_min_delta', 0.0)))
        self.early_stop_dataset = str(getattr(self.args, 'early_stop_dataset', 'auto')).lower()
        self.early_stop_metric = str(getattr(self.args, 'early_stop_metric', 'auto')).lower()
        self.early_stop_best = float('inf')
        self.early_stop_bad_evals = 0
        self.early_stop_eval_count = 0
        self.early_stop_target_dataset = None
        self.early_stop_target_metric = None
        self.overall_selection_weights = self._build_overall_selection_weights()

        self._load_eval_vertex_subsets()

        # Parametric 3D human models
        self.smplx_neutral_11 = smplx.create(SMPLX_DIR, 'smplx', gender='neutral', use_pca=False, flat_hand_mean=True, num_betas=11).to(self.device)
        # SMPL models - use directory path (smplx library expects SMPL_{GENDER}.pkl files)
        self.smpl_male_10 = smplx.create(SMPL_DIR, 'smpl', gender='male').to(self.device)
        self.smpl_female_10 = smplx.create(SMPL_DIR, 'smpl', gender='female').to(self.device)
        with open(SMPLX2SMPL_REGRESSOR, 'rb') as f:
            self.smplx2smpl_regressor = torch.from_numpy(pickle.load(f)['matrix'].astype(np.float32)).to(self.device)
        self.smplx_lwrist_joint_idx = self._joint_index('left_wrist')
        self.smplx_rwrist_joint_idx = self._joint_index('right_wrist')
        self.smplx_neck_joint_idx = self._joint_index('neck')

        self.args.log_dir = os.path.join(self.args.save_dir, self.args.name)
        if self.is_main:
            os.makedirs(self.args.log_dir, exist_ok=True)

        self.args.ckpt_dir = os.path.join(self.args.log_dir, 'checkpoints')
        if self.is_main:
            os.makedirs(self.args.ckpt_dir, exist_ok=True)

        self.args.visu_dir = os.path.join(self.args.log_dir, 'visu')
        if self.is_main:
            os.makedirs(self.args.visu_dir, exist_ok=True)

        if self.is_main:
            self.writer = SummaryWriter(self.args.log_dir)
        else:
            self.writer = None

    def _load_eval_vertex_subsets(self):
        eval_datasets = {str(name).lower() for name in ensure_list(self.args.val_data)}
        if not self.args.eval_only and int(getattr(self.args, 'final_full_eval', 1)) == 1:
            final_datasets = getattr(self.args, 'final_eval_data', ['BEDLAM', 'AGORA', 'EHF', 'THREEDPW'])
            eval_datasets.update(str(name).lower() for name in ensure_list(final_datasets))

        parts = getattr(self.args, 'eval_parts', None)
        required_parts = {'hand'} if parts is None and 'ehf' in eval_datasets else set(parts or [])
        smplx_eval = bool(eval_datasets & {'agora', 'bedlam', 'cuffs', 'ehf'})

        self.agora_body_verts_idx = None
        self.smplx_face_verts_idx = None
        self.smplx_lhand_verts_idx = None
        self.smplx_rhand_verts_idx = None
        self.smplx_hand_verts_idx = None
        if not smplx_eval:
            return

        self.agora_body_verts_idx = self._load_numpy_vertex_indices(
            'body_verts_smplx.npy', 'body vertex subset for AGORA B-PVE and NMVE',
            required='agora' in eval_datasets,
        )
        if parts is None or 'face' in required_parts:
            self.smplx_face_verts_idx = self._load_numpy_vertex_indices(
                'SMPL-X__FLAME_vertex_ids.npy', 'face vertex subset',
                required='face' in required_parts,
            )
        if parts is None or 'hand' in required_parts:
            self.smplx_lhand_verts_idx, self.smplx_rhand_verts_idx = self._load_smplx_hand_vertex_indices(
                required='hand' in required_parts,
            )
            self.smplx_hand_verts_idx = self._combine_vertex_indices(
                self.smplx_lhand_verts_idx, self.smplx_rhand_verts_idx,
            )

    @staticmethod
    def _find_vertex_subset_file(filename, description, required):
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        expected_path = os.path.join(repo_root, 'checkpoints', 'smplx', filename)
        upstream_path = os.path.normpath(os.path.join(repo_root, '..', 'agora_evaluation', 'utils', filename))
        for path in (expected_path, upstream_path):
            if os.path.isfile(path):
                return path
        if required:
            raise FileNotFoundError(f"Missing {description}. Place {filename} at {expected_path}.")
        return None

    def _load_numpy_vertex_indices(self, filename, description, required):
        path = self._find_vertex_subset_file(filename, description, required)
        if path is None:
            return None
        try:
            data = np.load(path, allow_pickle=True)
        except (OSError, ValueError, EOFError, pickle.UnpicklingError) as exc:
            raise ValueError(f"Cannot read {description} from {path}: {exc}") from exc
        indices = self._validate_vertex_indices(data, description, path)
        logger.info(f"Loaded {description} ({indices.numel()} vertices) from {path}")
        return indices

    def _load_smplx_hand_vertex_indices(self, required):
        description = 'SMPL-X hand vertex subsets'
        path = self._find_vertex_subset_file('MANO_SMPLX_vertex_ids.pkl', description, required)
        if path is None:
            return None, None
        try:
            with open(path, 'rb') as file:
                mapping = pickle.load(file, encoding='latin1')
        except (OSError, ValueError, EOFError, pickle.UnpicklingError) as exc:
            raise ValueError(f"Cannot read {description} from {path}: {exc}") from exc
        left = self._extract_named_vertex_indices(
            mapping, ('left_hand', 'left', 'lhand', 'left_hand_verts', 'left_hand_vertices'),
        )
        right = self._extract_named_vertex_indices(
            mapping, ('right_hand', 'right', 'rhand', 'right_hand_verts', 'right_hand_vertices'),
        )
        left_idx = self._validate_vertex_indices(left, 'left hand vertex subset', path)
        right_idx = self._validate_vertex_indices(right, 'right hand vertex subset', path)
        logger.info(f"Loaded {description} from {path}")
        return left_idx, right_idx

    def _validate_vertex_indices(self, data, description, path):
        try:
            values = self._normalize_vertex_index_array(data)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid {description} in {path}: {exc}") from exc
        if (
            values is None or values.size == 0 or values.dtype.kind not in 'iuf'
            or not np.isfinite(values).all() or (values < 0).any() or (values >= 10475).any()
            or not np.equal(values, values.astype(np.int64)).all()
        ):
            raise ValueError(f"Invalid {description} in {path}. Expected SMPL-X vertex indices in [0, 10475).")
        return torch.from_numpy(values.astype(np.int64)).to(self.device)

    @staticmethod
    def _normalize_vertex_index_array(arr):
        if arr is None:
            return None
        if isinstance(arr, np.ndarray) and arr.dtype != object and arr.ndim == 1:
            return arr.reshape(-1)
        if isinstance(arr, np.ndarray) and arr.size == 1:
            try:
                arr = arr.item()
            except Exception:
                return None
        if isinstance(arr, (list, tuple)):
            return np.asarray(arr).reshape(-1)
        if isinstance(arr, dict):
            for key in ['face', 'face_ids', 'vertex_ids', 'verts', 'indices']:
                if key in arr:
                    return Trainer._normalize_vertex_index_array(arr[key])
        return None

    def _extract_named_vertex_indices(self, mapping, names):
        if not isinstance(mapping, dict):
            return None
        for name in names:
            if name not in mapping:
                continue
            return mapping[name]
        return None

    @staticmethod
    def _combine_vertex_indices(*indices):
        valid = [idx.detach().cpu().numpy().reshape(-1) for idx in indices if isinstance(idx, torch.Tensor) and idx.numel() > 0]
        if len(valid) == 0:
            return None
        merged = np.unique(np.concatenate(valid).astype(np.int64))
        return torch.from_numpy(merged).long()

    @staticmethod
    def _joint_index(name):
        try:
            return JOINT_NAMES.index(name)
        except ValueError:
            logger.warning(f"SMPL-X joint '{name}' not found; related part metrics will fall back to pelvis alignment.")
            return None

    @staticmethod
    def _get_joint(joints, joint_idx):
        if joints is None or joint_idx is None:
            return None
        if joints.ndim != 2 or int(joints.shape[0]) <= int(joint_idx):
            return None
        return joints[int(joint_idx)]

    @staticmethod
    def _vertex_subset(v3d, vertex_idx):
        if vertex_idx is None:
            return None
        if v3d.ndim != 2:
            return None
        if not isinstance(vertex_idx, torch.Tensor):
            vertex_idx = torch.as_tensor(vertex_idx, dtype=torch.long, device=v3d.device)
        else:
            # index_select requires indices on the same device as source tensor.
            vertex_idx = vertex_idx.to(device=v3d.device, dtype=torch.long)
        if vertex_idx.numel() == 0:
            return None
        max_idx = int(vertex_idx.max().item())
        if max_idx >= int(v3d.shape[0]):
            return None
        return v3d.index_select(0, vertex_idx)

    @staticmethod
    def _mean_vertex_error_mm(v3d_gt_part, v3d_pred_part):
        if v3d_gt_part is None or v3d_pred_part is None:
            return None
        if v3d_gt_part.shape != v3d_pred_part.shape:
            return None
        return ((torch.sqrt(((v3d_gt_part - v3d_pred_part) ** 2).sum(-1))) * 1000).mean()

    def _subset_vertex_error(self, v3d_gt_ctx, v3d_pred_ctx, vertex_idx):
        v3d_gt_part = self._vertex_subset(v3d_gt_ctx, vertex_idx)
        v3d_pred_part = self._vertex_subset(v3d_pred_ctx, vertex_idx)
        return self._mean_vertex_error_mm(v3d_gt_part, v3d_pred_part)

    def _root_aligned_subset_vertex_error(self, v3d_gt, v3d_pred, vertex_idx, gt_root, pred_root):
        v3d_gt_part = self._vertex_subset(v3d_gt, vertex_idx)
        v3d_pred_part = self._vertex_subset(v3d_pred, vertex_idx)
        if v3d_gt_part is None or v3d_pred_part is None:
            return None
        if gt_root is not None and pred_root is not None:
            v3d_pred_part = v3d_pred_part - pred_root.reshape(1, 3) + gt_root.reshape(1, 3)
        return self._mean_vertex_error_mm(v3d_gt_part, v3d_pred_part)

    def _pa_subset_vertex_error(self, v3d_gt, v3d_pred, vertex_idx):
        v3d_gt_part = self._vertex_subset(v3d_gt, vertex_idx)
        v3d_pred_part = self._vertex_subset(v3d_pred, vertex_idx)
        if v3d_gt_part is None or v3d_pred_part is None:
            return None
        if v3d_gt_part.shape != v3d_pred_part.shape or int(v3d_gt_part.shape[0]) < 3:
            return None
        R, t, s = roma.rigid_points_registration(v3d_pred_part, v3d_gt_part, compute_scaling=True)
        v3d_pred_aligned = s * (R.reshape(1, 3, 3) @ v3d_pred_part.reshape(-1, 3, 1)).reshape(-1, 3) + t
        return self._mean_vertex_error_mm(v3d_gt_part, v3d_pred_aligned)

    @staticmethod
    def _mean_metric_values(*values):
        values = [value for value in values if value is not None]
        if len(values) == 0:
            return None
        total = values[0]
        for value in values[1:]:
            total = total + value
        return total / float(len(values))

    def _update_smplx_part_metrics(
        self,
        meters,
        v3d_gt_ctx,
        v3d_pred_ctx,
        pa_v3d_pred_ctx=None,
        v3d_gt_raw=None,
        v3d_pred_raw=None,
        j3d_gt=None,
        j3d_pred=None,
    ):
        if int(v3d_gt_ctx.shape[0]) != 10475 or int(v3d_pred_ctx.shape[0]) != 10475:
            return

        metric_values = {
            'body_mve': self._subset_vertex_error(v3d_gt_ctx, v3d_pred_ctx, self.agora_body_verts_idx),
        }

        if v3d_gt_raw is not None and v3d_pred_raw is not None:
            gt_lwrist = self._get_joint(j3d_gt, self.smplx_lwrist_joint_idx)
            pred_lwrist = self._get_joint(j3d_pred, self.smplx_lwrist_joint_idx)
            gt_rwrist = self._get_joint(j3d_gt, self.smplx_rwrist_joint_idx)
            pred_rwrist = self._get_joint(j3d_pred, self.smplx_rwrist_joint_idx)
            gt_neck = self._get_joint(j3d_gt, self.smplx_neck_joint_idx)
            pred_neck = self._get_joint(j3d_pred, self.smplx_neck_joint_idx)

            lhand_mve = self._root_aligned_subset_vertex_error(
                v3d_gt_raw,
                v3d_pred_raw,
                self.smplx_lhand_verts_idx,
                gt_lwrist,
                pred_lwrist,
            )
            rhand_mve = self._root_aligned_subset_vertex_error(
                v3d_gt_raw,
                v3d_pred_raw,
                self.smplx_rhand_verts_idx,
                gt_rwrist,
                pred_rwrist,
            )
            metric_values.update({
                'face_mve': self._root_aligned_subset_vertex_error(
                    v3d_gt_raw,
                    v3d_pred_raw,
                    self.smplx_face_verts_idx,
                    gt_neck,
                    pred_neck,
                ),
                'lhand_mve': lhand_mve,
                'rhand_mve': rhand_mve,
                'hand_mve': self._mean_metric_values(lhand_mve, rhand_mve),
            })
        else:
            metric_values.update({
                'face_mve': self._subset_vertex_error(v3d_gt_ctx, v3d_pred_ctx, self.smplx_face_verts_idx),
                'lhand_mve': self._subset_vertex_error(v3d_gt_ctx, v3d_pred_ctx, self.smplx_lhand_verts_idx),
                'rhand_mve': self._subset_vertex_error(v3d_gt_ctx, v3d_pred_ctx, self.smplx_rhand_verts_idx),
                'hand_mve': self._subset_vertex_error(v3d_gt_ctx, v3d_pred_ctx, self.smplx_hand_verts_idx),
            })

        for metric_name, metric_value in metric_values.items():
            if metric_value is not None:
                meters[metric_name].update(metric_value.item())

        if pa_v3d_pred_ctx is None:
            return

        pa_metric_values = {
            'pa_body_mve': self._subset_vertex_error(v3d_gt_ctx, pa_v3d_pred_ctx, self.agora_body_verts_idx),
        }
        if v3d_gt_raw is not None and v3d_pred_raw is not None:
            pa_lhand_mve = self._pa_subset_vertex_error(v3d_gt_raw, v3d_pred_raw, self.smplx_lhand_verts_idx)
            pa_rhand_mve = self._pa_subset_vertex_error(v3d_gt_raw, v3d_pred_raw, self.smplx_rhand_verts_idx)
            pa_metric_values.update({
                'pa_face_mve': self._pa_subset_vertex_error(v3d_gt_raw, v3d_pred_raw, self.smplx_face_verts_idx),
                'pa_lhand_mve': pa_lhand_mve,
                'pa_rhand_mve': pa_rhand_mve,
                'pa_hand_mve': self._mean_metric_values(pa_lhand_mve, pa_rhand_mve),
            })
        else:
            pa_metric_values.update({
                'pa_face_mve': self._subset_vertex_error(v3d_gt_ctx, pa_v3d_pred_ctx, self.smplx_face_verts_idx),
                'pa_lhand_mve': self._subset_vertex_error(v3d_gt_ctx, pa_v3d_pred_ctx, self.smplx_lhand_verts_idx),
                'pa_rhand_mve': self._subset_vertex_error(v3d_gt_ctx, pa_v3d_pred_ctx, self.smplx_rhand_verts_idx),
                'pa_hand_mve': self._subset_vertex_error(v3d_gt_ctx, pa_v3d_pred_ctx, self.smplx_hand_verts_idx),
            })
        for metric_name, metric_value in pa_metric_values.items():
            if metric_value is not None:
                meters[metric_name].update(metric_value.item())

    @staticmethod
    def _agora_body_pelvis(joints):
        return joints[[1, 2]].mean(0, keepdim=True)

    def _get_agora_matching_inputs(self, gt):
        if 'match_j2d' in gt:
            kp2d_gts = gt['match_j2d'].detach().cpu().numpy()
        else:
            kp2d_gts = gt['j2d'].detach().cpu().numpy()
        kp2d_gts = kp2d_gts[:, :24]
        valid_mask = np.ones(kp2d_gts.shape[:-1], dtype=np.bool_)
        if 'agora_valid' in gt:
            valid_gts = gt['agora_valid'].detach().cpu().numpy().astype(np.bool_)
        else:
            valid_gts = np.ones((kp2d_gts.shape[0],), dtype=np.bool_)
        return kp2d_gts, valid_mask, valid_gts

    @staticmethod
    def _compute_kp_diag_stats(kps, img_size):
        if kps is None or len(kps) == 0:
            return {
                'num_instances': 0,
                'num_joints': 0,
                'min_x': 0.0,
                'max_x': 0.0,
                'min_y': 0.0,
                'max_y': 0.0,
                'median_w': 0.0,
                'median_h': 0.0,
                'out_of_bounds_pct': 0.0,
            }

        xy = kps[..., :2]
        min_xy = xy.min(axis=1)
        max_xy = xy.max(axis=1)
        widths = max_xy[:, 0] - min_xy[:, 0]
        heights = max_xy[:, 1] - min_xy[:, 1]
        out_of_bounds = (
            (xy[..., 0] < 0.0)
            | (xy[..., 0] > float(img_size))
            | (xy[..., 1] < 0.0)
            | (xy[..., 1] > float(img_size))
        )

        return {
            'num_instances': int(kps.shape[0]),
            'num_joints': int(kps.shape[1]),
            'min_x': float(xy[..., 0].min()),
            'max_x': float(xy[..., 0].max()),
            'min_y': float(xy[..., 1].min()),
            'max_y': float(xy[..., 1].max()),
            'median_w': float(np.median(widths)) if len(widths) > 0 else 0.0,
            'median_h': float(np.median(heights)) if len(heights) > 0 else 0.0,
            'out_of_bounds_pct': float(out_of_bounds.mean() * 100.0),
        }

    def _log_agora_matching_diag(self, kp2d_gts, kp2d_preds, valid_gts, bestMatch, falsePositives, misses):
        valid_gt_count = int(valid_gts.sum()) if valid_gts is not None else int(len(kp2d_gts))
        invalid_gt_count = int((~valid_gts).sum()) if valid_gts is not None else 0

        gt_stats = self._compute_kp_diag_stats(kp2d_gts, self.args.img_size)
        pred_stats = self._compute_kp_diag_stats(kp2d_preds, self.args.img_size)
        logger.info("[DEBUG][AGORA-MATCH] -----")
        logger.info(
            f"[DEBUG][AGORA-MATCH] counts: gt_total={len(kp2d_gts)}, gt_valid={valid_gt_count}, "
            f"gt_invalid_filtered={invalid_gt_count}, pred={len(kp2d_preds)}, "
            f"matches={len(bestMatch)}, misses={len(misses)}, fp={len(falsePositives)}"
        )
        logger.info(
            f"[DEBUG][AGORA-MATCH] gt_range: x[{gt_stats['min_x']:.1f}, {gt_stats['max_x']:.1f}], "
            f"y[{gt_stats['min_y']:.1f}, {gt_stats['max_y']:.1f}], "
            f"bbox_med=({gt_stats['median_w']:.1f}, {gt_stats['median_h']:.1f}), "
            f"oob={gt_stats['out_of_bounds_pct']:.2f}%"
        )
        logger.info(
            f"[DEBUG][AGORA-MATCH] pred_range: x[{pred_stats['min_x']:.1f}, {pred_stats['max_x']:.1f}], "
            f"y[{pred_stats['min_y']:.1f}, {pred_stats['max_y']:.1f}], "
            f"bbox_med=({pred_stats['median_w']:.1f}, {pred_stats['median_h']:.1f}), "
            f"oob={pred_stats['out_of_bounds_pct']:.2f}%"
        )
        if gt_stats['median_w'] > 1e-6:
            ratio_w = pred_stats['median_w'] / gt_stats['median_w']
            logger.info(f"[DEBUG][AGORA-MATCH] bbox_width_ratio(pred/gt)={ratio_w:.3f}")
        if gt_stats['median_h'] > 1e-6:
            ratio_h = pred_stats['median_h'] / gt_stats['median_h']
            logger.info(f"[DEBUG][AGORA-MATCH] bbox_height_ratio(pred/gt)={ratio_h:.3f}")
        logger.info("[DEBUG][AGORA-MATCH] -----")

    def _model_state_dict(self):
        return normalized_state_dict(unwrap_model(self.model).state_dict())

    def _build_checkpoint_dict(self, extra=None):
        save_dict = {
            'epoch': self.current_epoch,
            'iter': self.current_iter,
            'model_state_dict': self._model_state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'scaler_state_dict': self.scaler.state_dict(),
            'args': self.args,
            'best_pve': self.best_pve,
            'best_agora_nmve': self.best_agora_nmve,
            'best_metrics': self.best_metrics,
            'best_overall_score': self.best_overall_score,
            'best_overall_metrics': self.best_overall_metrics,
            'overall_metric_references': self.overall_metric_references,
        }
        if extra:
            save_dict.update(extra)
        return save_dict

    @staticmethod
    def _sanitize_checkpoint_prefix(name):
        cleaned = []
        for ch in str(name):
            if ch.isalnum() or ch in {'-', '_', '.', '+'}:
                cleaned.append(ch)
            else:
                cleaned.append('_')
        prefix = ''.join(cleaned).strip('._')
        return prefix or 'checkpoint'

    def _checkpoint_prefix(self):
        return self._sanitize_checkpoint_prefix(getattr(self.args, 'name', 'checkpoint'))

    def _checkpoint_filename(self, kind='best_overall', epoch=None):
        prefix = self._checkpoint_prefix()
        if kind == 'epoch':
            if epoch is None:
                raise ValueError("epoch checkpoint name requires an epoch")
            return f"{prefix}_epoch_{int(epoch):05d}.pt"
        if kind == 'best_overall':
            return f"{prefix}_best.pt"
        raise ValueError(f"Unknown checkpoint kind: {kind}")

    def _checkpoint_path(self, kind='best_overall', epoch=None):
        return os.path.join(self.args.ckpt_dir, self._checkpoint_filename(kind, epoch))

    def _legacy_checkpoint_path(self, kind='best_overall', epoch=None):
        if kind == 'epoch':
            if epoch is None:
                raise ValueError("legacy epoch checkpoint name requires an epoch")
            return os.path.join(self.args.ckpt_dir, f"{int(epoch):05d}.pt")
        if kind == 'best_overall':
            return os.path.join(self.args.ckpt_dir, "best_overall.pt")
        raise ValueError(f"Unknown checkpoint kind: {kind}")

    def _resolve_existing_checkpoint_path(self, kind='best_overall', epoch=None):
        candidates = [
            self._checkpoint_path(kind, epoch),
            self._legacy_checkpoint_path(kind, epoch),
        ]
        for candidate in candidates:
            if os.path.isfile(candidate):
                return candidate
        if kind == 'best_overall':
            named_best = sorted(glob.glob(os.path.join(self.args.ckpt_dir, "*_best.pt")))
            if len(named_best) == 1:
                return named_best[0]
        return candidates[0]

    @staticmethod
    def _is_valid_metric(value):
        return value is not None and np.isfinite(value) and value >= 0

    def _build_overall_selection_weights(self):
        val_names = [str(name).lower() for name in ensure_list(getattr(self.args, 'val_data', []))]
        if len(val_names) == 0:
            return {}

        raw_weights = normalize_sequence_arg(
            getattr(self.args, 'overall_selection_weights', 1.0),
            len(val_names),
            'overall_selection_weights',
            float,
            allow_broadcast=True,
        )
        if any(weight <= 0 for weight in raw_weights):
            raise ValueError(f"overall_selection_weights must all be > 0, got {raw_weights}")
        return {name: float(weight) for name, weight in zip(val_names, raw_weights)}

    def _compute_overall_score(self, val_results, update_references=True):
        components = []
        weighted_sum = 0.0
        total_weight = 0.0

        for eval_result in val_results:
            dataset_name = str(eval_result['dataset_name']).lower()
            metric_name = eval_result.get('selection_metric_name', 'pve')
            metric_value = eval_result.get('selection_metric_value')
            metric_count = int(eval_result.get(f'{metric_name}_count', 0))
            if metric_count <= 0 or not self._is_valid_metric(metric_value):
                continue

            reference_value = self.overall_metric_references.get(dataset_name, None)
            if (reference_value is None or not self._is_valid_metric(reference_value)) and update_references:
                self.overall_metric_references[dataset_name] = metric_value
                reference_value = metric_value

            if reference_value is None or not self._is_valid_metric(reference_value):
                continue

            weight = float(self.overall_selection_weights.get(dataset_name, 1.0))
            normalized_score = metric_value / max(reference_value, 1e-8)
            weighted_sum += weight * normalized_score
            total_weight += weight
            components.append(
                {
                    'dataset_name': dataset_name,
                    'metric_name': metric_name,
                    'metric_value': metric_value,
                    'reference_value': float(reference_value),
                    'normalized_score': float(normalized_score),
                    'weight': weight,
                }
            )

        if total_weight <= 0 or len(components) == 0:
            return None

        components.sort(key=lambda item: item['dataset_name'])
        return {
            'overall_score': float(weighted_sum / total_weight),
            'dataset_count': len(components),
            'components': components,
        }

    def _format_overall_result(self, overall_result):
        parts = []
        for item in overall_result.get('components', []):
            parts.append(
                f"{item['dataset_name']}:{item['metric_name']}={item['metric_value']:.2f}"
                f" ({item['normalized_score']:.3f}x)"
            )
        joined = ", ".join(parts)
        return f"overall: score={overall_result['overall_score']:.4f}; {joined}"

    def _format_metric_value(self, eval_result, key, count_key=None, precision=2, unit=""):
        if count_key is None:
            count_key = f'{key}_count'
        if count_key in eval_result and int(eval_result.get(count_key, 0)) <= 0:
            return "n/a"
        value = eval_result.get(key, None)
        if value is None or not np.isfinite(float(value)):
            return "n/a"
        return f"{float(value):.{precision}f}{unit}"

    def _get_selection_metric(self, eval_result):
        dataset_name = eval_result['dataset_name']
        if dataset_name == 'agora':
            metric_name = getattr(self.args, 'agora_selection_metric', 'nmve')
            if metric_name not in ['nmve', 'b_pve', 'pve']:
                metric_name = 'nmve'
        else:
            metric_name = 'pve'

        metric_value = eval_result.get(metric_name, float('inf'))
        metric_count = eval_result.get(f'{metric_name}_count', 0)
        if metric_count <= 0 or not self._is_valid_metric(metric_value):
            metric_value = float('inf')
        return metric_name, metric_value

    def _format_eval_result(self, eval_result):
        dataset_name = eval_result['dataset_name']
        if dataset_name == 'agora':
            return (
                f"{dataset_name}: NMVE={self._format_metric_value(eval_result, 'nmve', unit='mm')}, "
                f"B-PVE={self._format_metric_value(eval_result, 'b_pve', unit='mm')}, "
                f"B-MPJPE={self._format_metric_value(eval_result, 'b_mpjpe', unit='mm')}, "
                f"F1={self._format_metric_value(eval_result, 'f1_score')}, "
                f"Recall={self._format_metric_value(eval_result, 'recall')}"
            )
        if dataset_name == 'bedlam':
            parts = [f"FullBody-MVE={self._format_metric_value(eval_result, 'pve', unit='mm')}"]
            if eval_result.get('body_mve_count', 0) > 0:
                parts.append(f"Body-MVE={eval_result['body_mve']:.2f}mm")
            if eval_result.get('face_mve_count', 0) > 0:
                parts.append(f"Face-MVE={eval_result['face_mve']:.2f}mm")
            if eval_result.get('lhand_mve_count', 0) > 0:
                parts.append(f"LHand-MVE={eval_result['lhand_mve']:.2f}mm")
            if eval_result.get('rhand_mve_count', 0) > 0:
                parts.append(f"RHand-MVE={eval_result['rhand_mve']:.2f}mm")
            parts.append(f"F1={eval_result.get('f1_score_01', eval_result['f1_score'] / 100.0):.3f}")
            return f"{dataset_name}: " + ", ".join(parts)
        if dataset_name == 'ehf':
            parts = [
                f"PVE-All={self._format_metric_value(eval_result, 'pve', unit='mm')}",
                f"PA-PVE-All={self._format_metric_value(eval_result, 'pa_pve', unit='mm')}",
            ]
            if eval_result.get('hand_mve_count', 0) > 0:
                parts.append(f"PVE-Hands={eval_result['hand_mve']:.2f}mm")
            if eval_result.get('face_mve_count', 0) > 0:
                parts.append(f"PVE-Face={eval_result['face_mve']:.2f}mm")
            if eval_result.get('pa_hand_mve_count', 0) > 0:
                parts.append(f"PA-PVE-Hands={eval_result['pa_hand_mve']:.2f}mm")
            if eval_result.get('pa_face_mve_count', 0) > 0:
                parts.append(f"PA-PVE-Face={eval_result['pa_face_mve']:.2f}mm")
            return f"{dataset_name}: " + ", ".join(parts)
        return f"{dataset_name}: PVE={self._format_metric_value(eval_result, 'pve', unit='mm')}"

    def _resolve_early_stop_target(self, val_results):
        if len(val_results) == 0:
            return None, None

        if self.early_stop_target_dataset is None:
            if self.early_stop_dataset != 'auto':
                dataset_name = self.early_stop_dataset
            else:
                available_names = [r['dataset_name'] for r in val_results]
                dataset_name = 'agora' if 'agora' in available_names else available_names[0]
            self.early_stop_target_dataset = dataset_name

        target_result = next(
            (r for r in val_results if r['dataset_name'] == self.early_stop_target_dataset),
            None,
        )
        if target_result is None:
            target_result = val_results[0]
            if self.is_main:
                logger.warning(
                    f"[EARLY-STOP] Requested dataset '{self.early_stop_target_dataset}' not found in validation results. "
                    f"Fallback to '{target_result['dataset_name']}'."
                )

        if self.early_stop_target_metric is None:
            if self.early_stop_metric != 'auto':
                metric_name = self.early_stop_metric
            else:
                metric_name = target_result.get('selection_metric_name', 'pve')
            self.early_stop_target_metric = metric_name

        metric_name = self.early_stop_target_metric
        if metric_name not in target_result:
            fallback_metric = target_result.get('selection_metric_name', 'pve')
            if fallback_metric not in target_result:
                fallback_metric = 'pve'
            if self.is_main:
                logger.warning(
                    f"[EARLY-STOP] Metric '{metric_name}' not found for dataset '{target_result['dataset_name']}'. "
                    f"Fallback to '{fallback_metric}'."
                )
            metric_name = fallback_metric

        return target_result, metric_name

    def _update_early_stopping(self, val_results, display_epoch):
        if self.early_stop_patience <= 0:
            return False

        if self.early_stop_dataset == 'overall':
            overall_result = self._compute_overall_score(val_results, update_references=False)
            if overall_result is None or overall_result.get('dataset_count', 0) <= 0:
                if self.is_main:
                    logger.warning(
                        f"[EARLY-STOP] Skip eval at epoch {display_epoch}: overall score is unavailable."
                    )
                return False

            metric_name = 'overall'
            metric_value = float(overall_result['overall_score'])
            metric_count = int(overall_result.get('dataset_count', 0))
            target_name = 'overall'
        else:
            target_result, metric_name = self._resolve_early_stop_target(val_results)
            if target_result is None:
                return False

            metric_value = target_result.get(metric_name, float('inf'))
            metric_count = target_result.get(f'{metric_name}_count', 0)
            target_name = target_result['dataset_name']
            if metric_count <= 0 or not self._is_valid_metric(metric_value):
                if self.is_main:
                    logger.warning(
                        f"[EARLY-STOP] Skip eval at epoch {display_epoch}: invalid metric "
                        f"{target_name}/{metric_name}={metric_value} (count={metric_count})."
                    )
                return False

        self.early_stop_eval_count += 1
        improved = False
        improvement_margin = float('nan')
        if (not np.isfinite(self.early_stop_best)) or (metric_value < (self.early_stop_best - self.early_stop_min_delta)):
            if np.isfinite(self.early_stop_best):
                improvement_margin = self.early_stop_best - metric_value
            self.early_stop_best = metric_value
            self.early_stop_bad_evals = 0
            improved = True
        else:
            if np.isfinite(self.early_stop_best):
                improvement_margin = self.early_stop_best - metric_value
            self.early_stop_bad_evals += 1

        if self.is_main:
            if improved:
                logger.info(
                    f"[EARLY-STOP] Improvement on {target_name}/{metric_name}: {metric_value:.4f} "
                    f"(eval#{self.early_stop_eval_count}, epoch={display_epoch}, "
                    f"delta={improvement_margin:.4f}, min_delta={self.early_stop_min_delta:.4f})."
                )
            else:
                logger.info(
                    f"[EARLY-STOP] No significant improvement on {target_name}/{metric_name}: "
                    f"current={metric_value:.4f}, best={self.early_stop_best:.4f}, "
                    f"delta={improvement_margin:.4f}, min_delta={self.early_stop_min_delta:.4f}, "
                    f"bad_evals={self.early_stop_bad_evals}/{self.early_stop_patience}."
                )

        return self.early_stop_bad_evals >= self.early_stop_patience

    def _prune_old_checkpoints(self):
        if int(getattr(self.args, 'prune_old_ckpt', 0)) != 1:
            return

        max_keep = int(getattr(self.args, 'nb_max_ckpt', 0))
        if max_keep <= 0:
            return

        patterns = [
            os.path.join(self.args.ckpt_dir, f"{self._checkpoint_prefix()}_epoch_[0-9][0-9][0-9][0-9][0-9].pt"),
            os.path.join(self.args.ckpt_dir, '[0-9][0-9][0-9][0-9][0-9].pt'),
        ]
        ckpt_paths = []
        for pattern in patterns:
            ckpt_paths.extend(glob.glob(pattern))
        ckpt_paths = sorted(set(ckpt_paths), key=os.path.getmtime)
        if len(ckpt_paths) <= max_keep:
            return

        for old_ckpt in ckpt_paths[:-max_keep]:
            try:
                os.remove(old_ckpt)
                if self.is_main:
                    print(f"Removed old checkpoint: {os.path.basename(old_ckpt)}")
            except OSError as exc:
                logger.warning(f"Failed to remove old checkpoint {old_ckpt}: {exc}")

    def _cleanup_non_overall_checkpoints(self):
        if not self.is_main:
            return
        if int(getattr(self.args, 'cleanup_intermediate_ckpt_on_success', 1)) != 1:
            return
        if not os.path.isdir(self.args.ckpt_dir):
            return
        best_overall_path = self._resolve_existing_checkpoint_path('best_overall')
        if not os.path.isfile(best_overall_path):
            logger.warning(
                "[CKPT-CLEANUP] best checkpoint is missing; keeping intermediate checkpoints."
            )
            return

        keep_names = {os.path.basename(best_overall_path)}
        patterns = [
            os.path.join(self.args.ckpt_dir, f"{self._checkpoint_prefix()}_epoch_[0-9][0-9][0-9][0-9][0-9].pt"),
            os.path.join(self.args.ckpt_dir, "[0-9][0-9][0-9][0-9][0-9].pt"),
            os.path.join(self.args.ckpt_dir, "best.pt"),
            os.path.join(self.args.ckpt_dir, "best_*.pt"),
            os.path.join(self.args.ckpt_dir, "*_best.pt"),
            os.path.join(self.args.ckpt_dir, f"{self._checkpoint_prefix()}_best_*.pt"),
        ]
        removed = []
        for pattern in patterns:
            for ckpt_path in sorted(glob.glob(pattern)):
                if os.path.basename(ckpt_path) in keep_names:
                    continue
                try:
                    os.remove(ckpt_path)
                    removed.append(os.path.basename(ckpt_path))
                except OSError as exc:
                    logger.warning(f"Failed to remove checkpoint {ckpt_path}: {exc}")
        if removed:
            msg = (
                "[CKPT-CLEANUP] Removed non-overall/intermediate checkpoints: "
                + ", ".join(removed)
            )
            logger.info(msg)
            print(msg)

    def _smpl_to_smplx_rotvec(self, y, idx_h, nhv):
        """
        Map SMPL pose parameters to SMPL-X format.
        SMPL: 24 joints (1 global + 23 body)
        SMPL-X: 55 joints (1 global + 21 body + 15 left hand + 15 right hand + 1 jaw + 2 eyes)
        Returns: rotvec of shape [nhv, 53, 3]
        """
        device = y['smpl_root_pose'].device

        root_pose = y['smpl_root_pose'][idx_h[0], idx_h[1]]
        body_pose = y['smpl_body_pose'][idx_h[0], idx_h[1]]

        smplx_body_pose = body_pose[:, :21, :]

        left_hand_pose = torch.zeros(nhv, 15, 3, device=device)
        right_hand_pose = torch.zeros(nhv, 15, 3, device=device)
        jaw_pose = torch.zeros(nhv, 1, 3, device=device)

        rotvec = torch.cat([root_pose, smplx_body_pose, left_hand_pose, 
                            right_hand_pose, jaw_pose], dim=1)

        return rotvec

    def prepare_gt(self, y, duplicate_multi_entry=False):
        target = {}

        bs, nhmax = y['valid_humans'].shape

        # Valid humans
        valid_h = y['valid_humans'] # [bs,nh_max]
        idx_h = torch.where(valid_h) # tuple of lenght=2
        nhv = int(valid_h.sum())
        if nhv <= 0:
            return None
        K = y['K'][idx_h[0]]

        has_smplx_params = 0
        direct_mesh_available = False
        if 'has_direct_mesh' in y:
            direct_mesh_mask = y['has_direct_mesh'][idx_h[0], idx_h[1]] > 0.5
            direct_mesh_available = bool(torch.all(direct_mesh_mask).item()) if nhv > 0 else False
        elif 'verts' in y and 'joints' in y:
            # Select direct-mesh supervision for homogeneous AGORA batches.
            direct_mesh_available = True

        if 'smplx_vertices' in y:
            # EHF provides GT vertices directly. Index valid humans explicitly so
            # batched evaluation (eval_batch_size > 1) keeps one mesh per image.
            verts = y['smplx_vertices'][idx_h[0], idx_h[1]].reshape(nhv, -1, 3)
            jts = self.smplx_neutral_11.J_regressor @ verts
        elif direct_mesh_available and 'verts' in y and 'joints' in y:
            # AGORA - directly provides vertices and joints
            verts = y['verts'][idx_h[0],idx_h[1]].reshape(nhv,-1,3)
            jts = y['joints'][idx_h[0],idx_h[1]].reshape(nhv,-1,3)
            has_smplx_params = 1
        elif 'smpl_root_pose' in y:
            out = self.smpl_male_10(
                    global_orient=y['smpl_root_pose'][idx_h[0],idx_h[1]].reshape(-1,3),
                    body_pose=y['smpl_body_pose'][idx_h[0],idx_h[1]].reshape(-1,23*3),
                    betas=y['smpl_shape'][idx_h[0],idx_h[1]].reshape(-1,10),
                    transl=y['smpl_transl'][idx_h[0],idx_h[1]].reshape(-1,3),
                    )
            verts, jts = out.vertices.reshape(nhv,-1,3), out.joints.reshape(nhv,-1,3)

            if int(y['smpl_gender_id'].max()) == 2:
                out_female = self.smpl_female_10(
                    global_orient=y['smpl_root_pose'][idx_h[0],idx_h[1]].reshape(-1,3),
                    body_pose=y['smpl_body_pose'][idx_h[0],idx_h[1]].reshape(-1,23*3),
                    betas=y['smpl_shape'][idx_h[0],idx_h[1]].reshape(-1,10),
                    transl=y['smpl_transl'][idx_h[0],idx_h[1]].reshape(-1,3),
                    )
                idx = torch.where(y['smpl_gender_id'] == 2)[1]
                verts[idx] = out_female.vertices.reshape(nhv,-1,3)[idx]
                jts[idx] = out_female.joints.reshape(nhv,-1,3)[idx]

            model = self.model.module if dist.is_initialized() else self.model
            if self.args.body_model == 'smplx' and model.training:
                has_smplx_params = 1
        elif 'smplx_root_pose' in y:
            # SMPLX forward on valid humans only - BEDLAM
            has_smplx_params = 1
            out = self.smplx_neutral_11(
                    global_orient=y['smplx_root_pose'][idx_h[0],idx_h[1]].reshape(-1,3),
                    body_pose=y['smplx_body_pose'][idx_h[0],idx_h[1]].reshape(-1,21*3),
                    jaw_pose=y['smplx_jaw_pose'][idx_h[0],idx_h[1]].reshape(-1,3),
                    leye_pose=y['smplx_leye_pose'][idx_h[0],idx_h[1]].reshape(-1,3),
                    reye_pose=y['smplx_reye_pose'][idx_h[0],idx_h[1]].reshape(-1,3),
                    left_hand_pose=y['smplx_left_hand_pose'][idx_h[0],idx_h[1]].reshape(-1,15*3),
                    right_hand_pose=y['smplx_right_hand_pose'][idx_h[0],idx_h[1]].reshape(-1,15*3),
                    betas=y['smplx_shape'][idx_h[0],idx_h[1]].reshape(-1,11),
                    transl=y['smplx_transl'][idx_h[0],idx_h[1]].reshape(-1,3),
                    expression=self.smplx_neutral_11.expression.repeat(nhv,1),
                    )
            verts, jts = out.vertices.reshape(nhv,-1,3), out.joints.reshape(nhv,-1,3)
        else:
            return None # no humans in the image - test time only
        j2d = perspective_projection(jts, K)
        v2d = perspective_projection(verts, K)

        # Translation of the primary keypoint
        root_joint_idx = JOINT_NAMES.index(self.args.person_center)
        target['transl'] = jts[:,root_joint_idx] # [nhv,3]
        target['transl_pelvis'] = jts[:,0] # [nhv,3]
        target['dist'] = jts[:,0,-1] # [nhv]

        # Encode the target distance using the configured representation.
        model = self.model.module if dist.is_initialized() else self.model
        if model.nearness:
            non_euclidean_dist = log_depth(target['dist'])
        else:
            non_euclidean_dist = target['dist']
        # Normalise by focal
        focal = K[:,0,0] # only focal of x
        non_euclidean_dist = focal_length_normalization(non_euclidean_dist, focal, fovn=60, img_size=model.img_size)
        target['dist_postprocessed'] = non_euclidean_dist

        # Fill in target
        target['v3d'] = verts
        target['j3d'] = jts
        target['j2d'] = j2d
        target['v2d'] = v2d
        # Keep mapping back to source image/person for batched evaluation.
        target['batch_idx'] = idx_h[0]
        target['human_slot_idx'] = idx_h[1]
        # Keep matching keypoints in the same resized/padded image coordinate system as predictions.
        # Raw AGORA `joints_2d` are in 1280x720 image space, while model outputs use `img_size` space.
        # Using projected joints here avoids a coordinate-system mismatch during matching.
        target['match_j2d'] = j2d
        if 'occlusion' in y:
            target['agora_occlusion'] = y['occlusion'][idx_h[0], idx_h[1]].reshape(-1)
        if 'is_valid' in y:
            target['agora_is_valid'] = y['is_valid'][idx_h[0], idx_h[1]].reshape(-1)
        if 'kid' in y:
            target['agora_kid'] = y['kid'][idx_h[0], idx_h[1]].reshape(-1)
        if 'agora_occlusion' in target or 'agora_is_valid' in target:
            agora_occ = target.get('agora_occlusion', torch.zeros(nhv, device=self.device))
            agora_is_valid = target.get('agora_is_valid', torch.ones(nhv, device=self.device))
            target['agora_valid'] = (agora_occ >= 0) & (agora_occ <= 90) & (agora_is_valid > 0.5)

        if has_smplx_params:
            if 'smpl_root_pose' in y:
                # SMPL data (3DPW) - map to SMPL-X format
                smpl_rotvec = self._smpl_to_smplx_rotvec(y, idx_h, nhv)
                target['rotvec'] = smpl_rotvec
                target['rotmat'] = roma.rotvec_to_rotmat(target['rotvec'])
                smpl_shape = y['smpl_shape'][idx_h[0],idx_h[1]]
                target['shape'] = torch.cat([smpl_shape, torch.zeros_like(smpl_shape[:,:1])], dim=-1)
            elif 'smplx_root_pose' in y:
                # SMPL-X data (BEDLAM/AGORA)
                target['rotvec'] = torch.cat([y['smplx_root_pose'],
                                            y['smplx_body_pose'],
                                            y['smplx_left_hand_pose'],
                                            y['smplx_right_hand_pose'],
                                            y['smplx_jaw_pose']],2)[idx_h[0],idx_h[1]]
                target['rotmat'] = roma.rotvec_to_rotmat(target['rotvec'])
                target['shape'] = y['smplx_shape'][idx_h[0],idx_h[1]]

        # Creating the target heatmap for the primary keypoint
        n_patch = self.args.img_size // model.patch_size

        if not (bool(getattr(model, 'multi_entry_detection', False)) and duplicate_multi_entry):
            pk = target['transl'].unsqueeze(1) # (nhv,3)
            pk_loc = perspective_projection(pk, K).squeeze(1)
            pk_coarse_loc = (pk_loc // model.patch_size).int() # (nhv,2)
            pk_idx = torch.clamp(pk_coarse_loc, 0, n_patch - 1) # (nhv,2)
            pk_offset = (pk_loc - (pk_idx + 0.5) * model.patch_size) / model.patch_size # normalize from -0.5 to 0.5 from the center of the patch

            # Scores & updating valid_humans according to occlusion - wap X and Y for scores only
            scores = torch.zeros((bs, n_patch, n_patch)).to(self.device)
            visible_humans = torch.ones(nhv).to(self.device) # by default no occlusion so all visible
            for k in range(nhv):
                i = int(idx_h[0][k]) # index of the batch size
                j = int(idx_h[1][k]) # index of the human in this image
                _x = pk_idx[k,1]
                _y = pk_idx[k,0]
                if scores[i,_x,_y] == 1:
                    valid_h[i,j] = 0
                    visible_humans[k] = 0
                else:
                    scores[i,_x,_y] = 1
            target['loc'] = pk_loc
            target['offset'] = pk_offset

            # Update with visibility indice
            _target = {}
            idx_vis = torch.where(visible_humans)[0]
            if idx_vis.numel() == 0:
                return None
            _target['idx'] = tuple([
                idx_h[0].to(self.device)[idx_vis],
                pk_idx[:,1].to(self.device)[idx_vis],
                pk_idx[:,0].to(self.device)[idx_vis],
                torch.zeros_like(idx_h[0].to(self.device)[idx_vis]) # to match the size of the forward model
                ])
            _target['scores'] = scores # [bs,patch_size,patch_size]
            _target['K'] = y['K']
            for k, v in target.items():
                _target[k] = v[idx_vis] # discard invisible humans due to occlusion/collision
            return _target

        entry_specs = [
            ("head", JOINT_NAMES.index("head"), 0),
            ("pelvis", JOINT_NAMES.index("pelvis"), 1),
        ]
        num_detection_channels = len(entry_specs)
        scores = torch.zeros(
            (bs, n_patch, n_patch, num_detection_channels), device=self.device
        )
        focal = K[:, 0, 0]

        entry_meta = []
        for entry_name, joint_idx, entry_type in entry_specs:
            transl_entry = jts[:, joint_idx]
            loc_entry = perspective_projection(transl_entry.unsqueeze(1), K).squeeze(1)
            dist_entry = transl_entry[:, 2]
            safe_dist_entry = torch.clamp(dist_entry, min=1e-6)
            if model.nearness:
                dist_post = log_depth(safe_dist_entry)
            else:
                dist_post = dist_entry
            dist_post = focal_length_normalization(
                dist_post,
                focal,
                fovn=60,
                img_size=model.img_size,
            )
            entry_meta.append(
                {
                    'name': entry_name,
                    'entry_type': entry_type,
                    'transl': transl_entry,
                    'loc': loc_entry,
                    'dist': dist_entry,
                    'dist_postprocessed': dist_post,
                }
            )

        inst_human_idx = []
        inst_batch_idx = []
        inst_patch_x = []
        inst_patch_y = []
        inst_entry_type = []
        inst_det_channel = []
        inst_loc = []
        inst_offset = []
        inst_transl = []
        inst_dist = []
        inst_dist_postprocessed = []
        occupied_entries = set()

        for human_idx in range(nhv):
            batch_idx = int(idx_h[0][human_idx].item())
            for meta in entry_meta:
                loc_entry = meta['loc'][human_idx]
                dist_entry = meta['dist'][human_idx]
                if (not torch.isfinite(loc_entry).all()) or (not torch.isfinite(dist_entry)):
                    continue
                if float(dist_entry.item()) <= 1e-3:
                    continue
                if (
                    float(loc_entry[0].item()) < 0.0
                    or float(loc_entry[0].item()) >= float(self.args.img_size)
                    or float(loc_entry[1].item()) < 0.0
                    or float(loc_entry[1].item()) >= float(self.args.img_size)
                ):
                    continue

                coarse_loc = (loc_entry // model.patch_size).int()
                patch_idx = torch.clamp(coarse_loc, 0, n_patch - 1)
                offset_entry = (loc_entry - (patch_idx + 0.5) * model.patch_size) / model.patch_size
                patch_x = int(patch_idx[1].item())
                patch_y = int(patch_idx[0].item())
                entry_type = int(meta['entry_type'])
                entry_key = (batch_idx, patch_x, patch_y, entry_type)
                if entry_key in occupied_entries:
                    continue

                occupied_entries.add(entry_key)
                det_channel = entry_type

                scores[batch_idx, patch_x, patch_y, det_channel] = 1
                inst_human_idx.append(human_idx)
                inst_batch_idx.append(batch_idx)
                inst_patch_x.append(patch_x)
                inst_patch_y.append(patch_y)
                inst_entry_type.append(entry_type)
                inst_det_channel.append(det_channel)
                inst_loc.append(loc_entry)
                inst_offset.append(offset_entry)
                inst_transl.append(meta['transl'][human_idx])
                inst_dist.append(meta['dist'][human_idx])
                inst_dist_postprocessed.append(meta['dist_postprocessed'][human_idx])

        if len(inst_human_idx) == 0:
            return None

        inst_human_idx = torch.as_tensor(inst_human_idx, device=self.device, dtype=torch.long)
        inst_batch_idx = torch.as_tensor(inst_batch_idx, device=self.device, dtype=torch.long)
        inst_patch_x = torch.as_tensor(inst_patch_x, device=self.device, dtype=torch.long)
        inst_patch_y = torch.as_tensor(inst_patch_y, device=self.device, dtype=torch.long)
        inst_entry_type = torch.as_tensor(inst_entry_type, device=self.device, dtype=torch.long)
        inst_det_channel = torch.as_tensor(inst_det_channel, device=self.device, dtype=torch.long)

        _target = {
            'idx': (
                inst_batch_idx,
                inst_patch_x,
                inst_patch_y,
                inst_det_channel,
            ),
            'scores': scores,
            'K': y['K'],
            'loc': torch.stack(inst_loc, dim=0),
            'offset': torch.stack(inst_offset, dim=0),
            'transl': torch.stack(inst_transl, dim=0),
            'dist': torch.stack(inst_dist, dim=0),
            'dist_postprocessed': torch.stack(inst_dist_postprocessed, dim=0),
            'entry_type': inst_entry_type,
            'det_channel': inst_det_channel,
        }
        for k, v in target.items():
            if k in {'loc', 'offset', 'transl', 'dist', 'dist_postprocessed'}:
                continue
            _target[k] = v[inst_human_idx]

        return _target

    def fit(self, data_train, l_data_val):

        start_epoch = self.current_epoch
        self.train_start_time = time.time()

        # Initialize training log file with timestamp (only on main process)
        if self.is_main:
            timestamp = time.strftime('%Y%m%d_%H%M%S')
            self.log_file = os.path.join(self.args.log_dir, f'training_{timestamp}.log')

            # Setup file handler for logger
            file_handler = logging.FileHandler(self.log_file)
            file_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
            logger.addHandler(file_handler)

            # Log environment info
            env_info = collect_env_info()
            env_str = format_env_info(env_info)
            logger.info(env_str)

            # Log distributed training info
            logger.info(f'Distributed training: {dist.is_initialized()}')
            if dist.is_initialized():
                logger.info(f'World size: {dist.get_world_size()}, Rank: {self.rank}')

            # Log config
            logger.info('Config:')
            for key, val in vars(self.args).items():
                logger.info(f'  {key}: {val}')

            # Log model info
            logger.info(f'Model: Multi-HMR with {self.args.body_model} body model')
            logger.info(f'Training datasets: {[d.dataset.name for d in data_train]}' if isinstance(data_train, list) else f'Training dataset: {data_train.dataset.name}')
            if hasattr(data_train.dataset, 'sampling_summary'):
                logger.info(f"Training mix summary: {data_train.dataset.sampling_summary()}")
            logger.info(f'Validation datasets: {[d.dataset.name for d in l_data_val]}')
            logger.info(f'Total epochs: {self.args.max_epochs}')
            logger.info(f'Batch size per GPU: {self.args.batch_size}')
            logger.info(f'Learning rate: {self.args.learning_rate}')
            logger.info(f'Initial best PVE: {self.best_pve if self.best_pve < float("inf") else "inf"}')
            logger.info(f'Initial best AGORA NMVE: {self.best_agora_nmve if self.best_agora_nmve < float("inf") else "inf"}')
            logger.info(
                f"Initial best overall score: "
                f"{self.best_overall_score if self.best_overall_score < float('inf') else 'inf'}"
            )
            if self.early_stop_patience > 0:
                logger.info(
                    f"Early stopping enabled: patience={self.early_stop_patience}, "
                    f"min_delta={self.early_stop_min_delta}, dataset={self.early_stop_dataset}, "
                    f"metric={self.early_stop_metric}"
                )
            else:
                logger.info("Early stopping disabled (early_stop_patience=0)")
            logger.info('------------------------------------------------------------')

        for epoch in range(start_epoch, self.args.max_epochs):
            display_epoch = self.current_epoch + 1
            stop_training = False
            if dist.is_initialized() and hasattr(data_train, 'sampler') and isinstance(data_train.sampler, DistributedSampler):
                data_train.sampler.set_epoch(epoch)
            elif hasattr(data_train, 'dataset') and hasattr(data_train.dataset, 'set_epoch'):
                data_train.dataset.set_epoch(epoch)
                if self.is_main and hasattr(data_train.dataset, 'sampling_summary'):
                    logger.info(f"Epoch {display_epoch} training mix summary: {data_train.dataset.sampling_summary()}")

            # Training
            timer_end = time.time()
            self.train_n_iters(data_train)
            train_n_iters_time = time.time() - timer_end

            # Checkpointing (only on main process) - every save_freq epochs
            save_freq = getattr(self.args, 'save_freq', 10)
            if self.is_main:
                if (self.current_epoch + 1) % save_freq == 0:
                    ckpt_path = self._checkpoint_path('epoch', display_epoch)
                    torch.save(self._build_checkpoint_dict(), ckpt_path)
                    print(f"Saved checkpoint: {os.path.basename(ckpt_path)}")
                    self._prune_old_checkpoints()

            # Evaluating (only on main process)
            timer_end = time.time()
            eval_freq = getattr(self.args, 'eval_freq', 50)
            # Evaluate after every completed epoch that matches eval_freq.

            

            should_eval = (self.current_epoch + 1) % eval_freq == 0

            # Synchronize all processes before evaluation
            if dist.is_initialized():
                dist.barrier()

            if self.is_main and should_eval:
                val_results = []
                val_loss_results = []
                best_updates = []
                save_val_visu = bool(getattr(self.args, 'save_val_visu', 0))
                monitor_val_loss = bool(getattr(self.args, 'monitor_val_loss', 0))
                val_loss_dataset = str(getattr(self.args, 'val_loss_dataset', 'bedlam')).lower()
                val_loss_max_batches = int(getattr(self.args, 'val_loss_max_batches', 100))
                for data_val in l_data_val:
                    eval_result = self.evaluate(data_val, save_visu=save_val_visu)
                    dataset_name = eval_result['dataset_name']
                    metric_name, metric_value = self._get_selection_metric(eval_result)
                    eval_result['selection_metric_name'] = metric_name
                    eval_result['selection_metric_value'] = metric_value
                    val_results.append(eval_result)
                    if monitor_val_loss and dataset_name.lower() == val_loss_dataset:
                        try:
                            val_loss_results.append(
                                self.evaluate_loss(data_val, max_batches=val_loss_max_batches)
                            )
                        except Exception as exc:
                            logger.warning(
                                f"[WARNING] Validation loss evaluation failed on {dataset_name}: {exc}"
                            )

                    old_best_agora_nmve = self.best_agora_nmve
                    prev_dataset_metrics = self.best_metrics.get(dataset_name, {})
                    prev_dataset_metric_name = prev_dataset_metrics.get('metric_name', metric_name)
                    prev_dataset_metric_value = prev_dataset_metrics.get('metric_value', float('inf'))
                    if not self._is_valid_metric(prev_dataset_metric_value):
                        prev_dataset_metric_value = float('inf')
                    if self._is_valid_metric(eval_result.get('pve')) and eval_result['pve'] < self.best_pve:
                        self.best_pve = eval_result['pve']

                    improved = False
                    if dataset_name == 'agora':
                        if metric_value < old_best_agora_nmve:
                            self.best_agora_nmve = metric_value
                            improved = True
                    elif metric_name == 'pve':
                        # Track the best checkpoint for each dataset.

                        if metric_name != prev_dataset_metric_name or metric_value < prev_dataset_metric_value:
                            improved = True

                    if improved:
                        tracked_metrics = {
                            'metric_name': metric_name,
                            'metric_value': metric_value,
                            'epoch': display_epoch,
                            'pve': eval_result['pve'],
                            'b_pve': eval_result['b_pve'],
                            'b_mpjpe': eval_result['b_mpjpe'],
                            'nmve': eval_result['nmve'],
                            'nmje': eval_result['nmje'],
                            'precision': eval_result['precision'],
                            'recall': eval_result['recall'],
                            'f1_score': eval_result['f1_score'],
                        }
                        self.best_metrics[dataset_name] = tracked_metrics

                        best_updates.append((dataset_name, metric_name, metric_value, tracked_metrics))

                overall_result = self._compute_overall_score(val_results, update_references=True)
                overall_best_update = None
                if overall_result is not None:
                    if self.writer is not None:
                        self.writer.add_scalar(
                            "overall-val/score",
                            overall_result['overall_score'],
                            self.current_iter,
                        )
                        self.writer.flush()

                    if overall_result['overall_score'] < self.best_overall_score:
                        self.best_overall_score = overall_result['overall_score']
                        self.best_overall_metrics = {
                            'epoch': display_epoch,
                            'overall_score': overall_result['overall_score'],
                            'components': overall_result['components'],
                        }
                        torch.save(
                            self._build_checkpoint_dict({
                                'best_dataset_name': 'overall',
                                'best_metric_name': 'overall',
                                'best_metric_value': overall_result['overall_score'],
                            }),
                            self._checkpoint_path('best_overall'),
                        )
                        overall_best_update = overall_result

                # Log validation results - MMDetection style
                for eval_result in val_results:
                    val_msg = (
                        f"Epoch [{display_epoch}/{self.args.max_epochs}] Validation - "
                        f"{self._format_eval_result(eval_result)}"
                    )
                    logger.info(val_msg)
                    print(val_msg)
                if overall_result is not None:
                    overall_msg = (
                        f"Epoch [{display_epoch}/{self.args.max_epochs}] Validation - "
                        f"{self._format_overall_result(overall_result)}"
                    )
                    logger.info(overall_msg)
                    print(overall_msg)
                for val_loss_result in val_loss_results:
                    ds = val_loss_result['dataset_name']
                    total_loss = val_loss_result.get('loss/total', 0.0)
                    processed = val_loss_result.get('processed_batches', 0)
                    val_loss_msg = (
                        f"Epoch [{display_epoch}/{self.args.max_epochs}] Validation Loss - "
                        f"{ds}: total={total_loss:.4f} (batches={processed})"
                    )
                    aux_loss_parts = []
                    for aux_key in [
                        'part_hand_gate_mean',
                    ]:
                        loss_key = f"loss/{aux_key}"
                        if val_loss_result.get(f'{loss_key}_count', 0) > 0:
                            aux_loss_parts.append(
                                f"{aux_key}={float(val_loss_result.get(loss_key, 0.0)):.4f}"
                            )
                    if aux_loss_parts:
                        val_loss_msg += "; " + ", ".join(aux_loss_parts)
                    logger.info(val_loss_msg)
                    print(val_loss_msg)

                    if self.writer is not None and val_loss_result.get('loss/total_count', 0) > 0:
                        ds_tag = ds.lower()
                        self.writer.add_scalar(
                            f"{ds_tag}-val-loss/total",
                            total_loss,
                            self.current_iter,
                        )
                        for k, v in val_loss_result.items():
                            if not k.startswith('loss/') or k == 'loss/total':
                                continue
                            if val_loss_result.get(f'{k}_count', 0) <= 0:
                                continue
                            self.writer.add_scalar(
                                f"{ds_tag}-val-loss/{k.split('/', 1)[1]}",
                                float(v),
                                self.current_iter,
                            )
                        self.writer.flush()
                for dataset_name, metric_name, metric_value, tracked_metrics in best_updates:
                    best_msg = (
                        f"Epoch [{display_epoch}/{self.args.max_epochs}] New best {dataset_name} model: "
                        f"{metric_name.upper()}={metric_value:.2f}mm"
                    )
                    if dataset_name == 'agora':
                        best_msg += (
                            f", B-PVE={self._format_metric_value(tracked_metrics, 'b_pve', unit='mm')}, "
                            f"F1={tracked_metrics['f1_score']:.2f}, Recall={tracked_metrics['recall']:.2f}"
                        )
                    logger.info(best_msg)
                    print(best_msg)
                if overall_best_update is not None:
                    overall_best_msg = (
                        f"Epoch [{display_epoch}/{self.args.max_epochs}] New best overall model: "
                        f"{self._format_overall_result(overall_best_update)}"
                    )
                    logger.info(overall_best_msg)
                    print(overall_best_msg)

                # Optional early stopping based on validation metric.
                stop_training = self._update_early_stopping(val_results, display_epoch)

            # Share stop decision with all ranks.
            if dist.is_initialized():
                stop_tensor = torch.tensor([1 if stop_training else 0], device=self.device, dtype=torch.int32)
                dist.broadcast(stop_tensor, src=0)
                stop_training = bool(stop_tensor.item())

            # Synchronize all processes after evaluation
            if dist.is_initialized():
                dist.barrier()

            evaluate_time = time.time() - timer_end

            # Flush metrics to tensorboard (only on main process)
            if self.is_main and self.writer is not None:
                self.writer.add_scalar(f"workload/train_n_iters", train_n_iters_time, self.current_epoch)
                self.writer.add_scalar(f"workload/evaluate", evaluate_time, self.current_epoch)
                self.writer.add_scalar(f"workload/ratio_trainVal", evaluate_time/(train_n_iters_time+evaluate_time), self.current_epoch)

            self.current_epoch += 1
            if stop_training:
                if self.is_main:
                    logger.info(
                        f"[EARLY-STOP] Triggered at epoch {self.current_epoch}/{self.args.max_epochs}. "
                        "Stopping training."
                    )
                break

        self.run_final_full_evaluation()
        self._cleanup_non_overall_checkpoints()
        return 1

    def _format_gpu_mem(self):
        """Get GPU memory usage in GB."""
        if torch.cuda.is_available():
            mem = torch.cuda.max_memory_allocated() / (1024 ** 3)
            return f"{mem:.1f}G"
        return "N/A"

    def _format_eta(self):
        """Estimate remaining training time."""
        elapsed = time.time() - self.train_start_time
        progress = (self.current_epoch + 1) / self.args.max_epochs
        if progress > 0:
            total_est = elapsed / progress
            remaining = total_est - elapsed
            hours = int(remaining // 3600)
            minutes = int((remaining % 3600) // 60)
            return f"{hours:02d}h{minutes:02d}m"
        return "--h--m"

    def train_n_iters(self, data):
        print(f"\nTRAIN: ")
        self.model.train()

        meters = {k: AverageMeter(k) for k in ['workload/data', 'workload/batch', 'workload/ratio_data']}

        # Track iteration timing for ETA calculation
        iter_times = []
        epoch_start_time = time.time()

        # Use global optimization steps for progress/ETA in both single GPU and DDP.
        iters_target = self.args.max_iter

        timer_end = time.time()

        # Display the main-rank batch progress.
        if self.is_main:
            data_iter = tqdm(data, desc=f"Epoch {self.current_epoch + 1}", total=len(data))
        else:
            data_iter = data

        for i, (x,y) in enumerate(data_iter):
            iter_start_time = time.time()

            # move tensor to device
            y = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in y.items()}
            data_time = time.time() - timer_end

            # preprare gt by computing mesh and 3d/2d joints
            gt = self.prepare_gt(y=y, duplicate_multi_entry=True)
            if gt is None:
                timer_end = time.time()
                continue

            # image to GPU
            x = x.to(self.device) # [bs,3,w,h]

            # Forward
            with torch.cuda.amp.autocast(enabled=bool(self.args.amp)):
                pred = self.model(x, is_training=True,
                                      idx=gt['idx'],
                                      K=gt['K'],
                                      gt_j2d=gt.get('j2d'),
                                      epoch=self.current_epoch,
                                      )

                # Loss
                loss, dict_loss = self.loss(pred, gt, epoch=self.current_epoch, img_size=self.args.img_size)

                # Monitor detection scores
                if 'scores' in pred and self.is_main and (self.current_iter + 1) % self.args.log_freq == 0:
                    with torch.no_grad():
                        pred_scores = pred['scores'].detach()
                        gt_scores = (gt['scores'] >= 1).float()
                        mean_pred_score = pred_scores.mean().item()
                        mean_gt_score = gt_scores.mean().item()
                        max_pred_score = pred_scores.max().item()
                        print(f"[DEBUG] Detection scores: pred_mean={mean_pred_score:.4f}, pred_max={max_pred_score:.4f}, gt_mean={mean_gt_score:.4f}")

                # optim step
                if not torch.isfinite(loss):
                    if self.is_main:
                        loss_parts = []
                        for lk, lv in dict_loss.items():
                            if isinstance(lv, torch.Tensor):
                                loss_parts.append(f"{lk}={lv.detach().float().item():.4g}")
                        print(
                            f"[WARNING] Non-finite loss at iter {self.current_iter}, "
                            f"skipping update. " + ', '.join(loss_parts[:16])
                        )
                    self.optimizer.zero_grad(set_to_none=True)
                    self.current_iter += 1
                    timer_end = time.time()
                    continue

                if self.scaler.is_enabled():
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                else:
                    loss.backward()

                # Calculate gradient norm (for logging only)
                total_norm = 0.0
                has_nan_grad = False
                bad_grad_names = []
                for name, p in self.model.named_parameters():
                    if p.grad is not None:
                        if torch.isnan(p.grad).any() or torch.isinf(p.grad).any():
                            has_nan_grad = True
                            if len(bad_grad_names) < 8:
                                bad_grad_names.append(name)
                            continue
                        param_norm = p.grad.data.norm(2)
                        total_norm += param_norm.item() ** 2
                grad_norm = total_norm ** 0.5
                grad_norm_post = grad_norm

                # Skip update if gradient is NaN or Inf
                if has_nan_grad or math.isnan(grad_norm) or math.isinf(grad_norm):
                    if self.is_main:
                        loss_parts = []
                        for lk, lv in dict_loss.items():
                            if isinstance(lv, torch.Tensor):
                                loss_parts.append(f"{lk}={lv.detach().float().item():.4g}")
                        bad = f"; bad_grad={bad_grad_names}" if bad_grad_names else ""
                        print(
                            f"[WARNING] NaN/Inf gradient detected at iter {self.current_iter}, "
                            f"skipping update{bad}. " + ', '.join(loss_parts[:16])
                        )
                    self.optimizer.zero_grad(set_to_none=True)
                    if self.scaler.is_enabled():
                        self.scaler.update()
                    self.current_iter += 1
                    timer_end = time.time()
                    continue

                grad_clip_norm = float(getattr(self.args, 'grad_clip_norm', 0.0))
                if grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip_norm)
                    total_norm_post = 0.0
                    for p in self.model.parameters():
                        if p.grad is not None:
                            param_norm = p.grad.data.norm(2)
                            total_norm_post += param_norm.item() ** 2
                    grad_norm_post = total_norm_post ** 0.5

                if self.scaler.is_enabled():
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)

                batch_time = time.time() - timer_end

                # Record metrics from the current rank.
                meters['workload/data'].update(data_time)
                meters['workload/batch'].update(batch_time)
                meters['workload/ratio_data'].update(data_time/batch_time)
                if 'grad_norm' not in meters:
                    meters['grad_norm'] = AverageMeter('grad_norm')
                if 'grad_norm_post' not in meters:
                    meters['grad_norm_post'] = AverageMeter('grad_norm_post')
                meters['grad_norm'].update(grad_norm)
                meters['grad_norm_post'].update(grad_norm_post)
                for k, v in dict_loss.items():
                    k_name = f"loss/{k}"
                    if k_name not in meters:
                        meters[k_name] = AverageMeter(k_name)
                    meters[k_name].update(dict_loss[k].item())

                # Log main-rank metrics at the configured interval.
                if self.is_main and (self.current_iter + 1) % self.args.log_freq == 0:
                    current_lr = self.scheduler.get_last_lr()[0]

                    # Get GPU memory in MB (like MMDetection)
                    if torch.cuda.is_available():
                        gpu_mem_mb = torch.cuda.max_memory_allocated() // (1024 * 1024)
                    else:
                        gpu_mem_mb = 0

                    # Calculate ETA
                    iter_times.append(time.time() - iter_start_time)
                    if len(iter_times) > 100:
                        iter_times.pop(0)
                    avg_iter_time = sum(iter_times) / len(iter_times)
                    remaining_iters = max(0, iters_target - self.current_iter - 1)
                    eta_seconds = avg_iter_time * remaining_iters
                    eta_str = f"{int(eta_seconds // 3600)}:{int((eta_seconds % 3600) // 60):02d}:{int(eta_seconds % 60):02d}"

                    # Format main-rank loss values.
                    loss_parts = []
                    for lk in ['total', 'bce', 'offset', 'rotmat', 'jaw_rotmat', 'expression', 'shape', 'dist', 'transl', 'j3d', 'v3d', 'j2d', 'v2d']:
                        mk = f"loss/{lk}"
                        if mk in meters:
                            loss_parts.append(f"{lk}: {meters[mk].avg:.4f}")
                            if lk == 'total' and 'grad_norm' in meters:
                                loss_parts.append(f"grad(pre): {meters['grad_norm'].avg:.4f}")
                                if 'grad_norm_post' in meters:
                                    loss_parts.append(f"grad(post): {meters['grad_norm_post'].avg:.4f}")
                    for lk in [
                        'part_hand_gate_mean',
                    ]:
                        mk = f"loss/{lk}"
                        if mk in meters:
                            loss_parts.append(f"{lk}: {meters[mk].avg:.4f}")

                    loss_str = ', '.join(loss_parts)

                    # Format the current-rank progress message.
                    log_msg = (f"Iter [{self.current_iter + 1}/{iters_target}] "
                               f"(Epoch {self.current_epoch + 1}, Batch {i + 1}/{len(data)})\t"
                               f"lr: {current_lr:.3e}, "
                               f"eta: {eta_str}, "
                               f"time: {batch_time:.3f}, "
                               f"data_time: {data_time:.3f}, "
                               f"memory: {gpu_mem_mb}MB, "
                               f"{loss_str}")

                    logger.info(log_msg)
                    print(log_msg)

                    # write meters to tensorboard
                    if self.writer is not None:
                        for k, v in meters.items():
                            self.writer.add_scalar(f"{k}", v.avg, self.current_iter)
                        self.writer.add_scalar("grad_norm", grad_norm, self.current_iter)
                        self.writer.add_scalar("grad_norm_post", grad_norm_post, self.current_iter)
                        self.writer.add_scalar("lr", current_lr, self.current_iter)
                        self.writer.flush()
                    sys.stdout.flush()

                self.current_iter += 1

                timer_end = time.time()

        return 1

    @torch.no_grad()
    def evaluate_loss(self, data, max_batches=100):
        """Compute lightweight validation loss on a capped number of batches."""
        logger.info(
            f"Starting validation-loss pass on {data.dataset.name} "
            f"(max_batches={max_batches if max_batches > 0 else 'all'})..."
        )
        self.model.eval()
        eval_model = self.model.module if isinstance(self.model, DDP) else self.model

        loss_meters = {'loss/total': AverageMeter('loss/total')}
        processed_batches = 0

        for _, (x, y) in enumerate(tqdm(data)):
            if max_batches > 0 and processed_batches >= max_batches:
                break

            y = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in y.items()}
            gt = self.prepare_gt(y=y, duplicate_multi_entry=True)
            if gt is None:
                continue

            x = x.to(self.device)
            with torch.cuda.amp.autocast(enabled=bool(self.args.amp)):
                pred = eval_model(
                    x,
                    is_training=True,
                    idx=gt['idx'],
                    K=gt['K'],
                    gt_j2d=gt.get('j2d'),
                    epoch=self.current_epoch,
                )
                loss, dict_loss = self.loss(pred, gt, epoch=self.current_epoch, img_size=self.args.img_size)

            loss_meters['loss/total'].update(loss.item())
            for k, v in dict_loss.items():
                meter_key = f"loss/{k}"
                if meter_key not in loss_meters:
                    loss_meters[meter_key] = AverageMeter(meter_key)
                loss_meters[meter_key].update(float(v.item()))
            processed_batches += 1

        result = {
            'dataset_name': data.dataset.name,
            'processed_batches': processed_batches,
        }
        for k, meter in loss_meters.items():
            result[k] = float(meter.avg) if meter.count > 0 else 0.0
            result[f'{k}_count'] = int(meter.count)
        return result

    def _aggregate_eval_meters(self, meters):
        if not dist.is_initialized():
            return

        meter_names = list(meters.keys())
        if len(meter_names) == 0:
            return

        stats = torch.zeros((len(meter_names), 2), dtype=torch.float64, device=self.device)
        for idx, name in enumerate(meter_names):
            meter = meters[name]
            meter_sum = meter.sum
            if isinstance(meter_sum, torch.Tensor):
                meter_sum = float(meter_sum.detach().cpu().item())
            stats[idx, 0] = float(meter_sum)
            stats[idx, 1] = float(meter.count)

        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        for idx, name in enumerate(meter_names):
            meter = meters[name]
            meter.sum = float(stats[idx, 0].item())
            meter.count = int(round(float(stats[idx, 1].item())))
            meter.avg = meter.sum / meter.count if meter.count > 0 else 0.0
            meter.val = meter.avg

    def _aggregate_eval_counts(self, *values):
        if not dist.is_initialized():
            return tuple(int(v) for v in values)
        tensor = torch.tensor(values, dtype=torch.float64, device=self.device)
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        return tuple(int(round(float(v))) for v in tensor.detach().cpu().tolist())

    @torch.no_grad()
    def evaluate(self, data, save_visu=False, distributed=False, log_prefix=""):
        log_enabled = self.is_main or not (distributed and dist.is_initialized())
        if log_enabled:
            logger.info(f"{log_prefix}Starting evaluation...")
        self.model.eval()
        # In DDP runs, evaluation is executed on main rank only.
        # Use the underlying module to avoid collective sync in DDP forward.
        eval_model = self.model.module if isinstance(self.model, DDP) else self.model
        eval_det_thresh = self.args.det_thresh
        if getattr(self.args, 'eval_det_thresh', -1.0) > 0:
            eval_det_thresh = self.args.eval_det_thresh
        if log_enabled:
            logger.info(f"{log_prefix}Eval settings: det_thresh={eval_det_thresh:.3f}, nms_kernel_size={self.args.nms_kernel_size}")

        meters = {k: AverageMeter(k) for k in [
            'pve',
            'pa_pve',
            'precision',
            'recall',
            'f1_score',
            'mpjpe',
            'pa_mpjpe',
            'b_mpjpe',
            'b_pve',
            'nmje',
            'nmve',
            'body_mve',
            'face_mve',
            'lhand_mve',
            'rhand_mve',
            'hand_mve',
            'pa_body_mve',
            'pa_face_mve',
            'pa_lhand_mve',
            'pa_rhand_mve',
            'pa_hand_mve',
        ]}
        count, miss, fp = 0, 0, 0
        diag_batches = 0
        diag_raw_gt = 0
        diag_valid_gt = 0
        diag_raw_pred = 0
        diag_valid_pred = 0
        diag_matches = 0
        diag_misses = 0
        diag_fp = 0

        data_iter = tqdm(data, disable=not log_enabled)
        for i, (x,y) in enumerate(data_iter):
            # move tensor to device
            y = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in y.items()}

            gt = self.prepare_gt(y=y, duplicate_multi_entry=False)
            if gt is None and y['valid_humans'].any():
                raise ValueError(f"Missing mesh annotations in {data.dataset.name}: {y['imagename']}")

            # Log ground-truth tensor summaries.
            if i == 0 and logger.isEnabledFor(logging.DEBUG):
                logger.debug("[DEBUG] GT Data Check:")
                logger.debug("  y keys: %s", list(y.keys()))
                logger.debug("  gt keys: %s", list(gt.keys()) if gt else None)
                if gt:
                    logger.debug("  gt['j2d'].shape: %s", gt['j2d'].shape)
                    if 'match_j2d' in gt:
                        logger.debug("  gt['match_j2d'].shape: %s", gt['match_j2d'].shape)
                    logger.debug("  gt['v3d'].shape: %s", gt['v3d'].shape)
                    logger.debug("  gt['transl_pelvis'] summary: %s", summarize_tensor(gt['transl_pelvis']))
                    logger.debug("  gt['j3d'].shape: %s", gt['j3d'].shape)

            # forward
            with torch.cuda.amp.autocast(enabled=bool(self.args.amp)):
                x = x.to(self.device) # [bs,3,w,h]
                # Use image-batch camera intrinsics for the model input.
                # Ground-truth intrinsics are indexed by valid people.
                K_orig = y['K'].to(self.device) if isinstance(y['K'], torch.Tensor) else y['K']
                if getattr(eval_model, 'expects_eval_batch', False):
                    pred = eval_model(
                        x,
                        y,
                        gt=gt,
                        is_training=False,
                        K=K_orig,
                        det_thresh=eval_det_thresh,
                        nms_kernel_size=self.args.nms_kernel_size,
                    )
                else:
                    pred = eval_model(x, is_training=False, K=K_orig,
                                      det_thresh=eval_det_thresh, nms_kernel_size=self.args.nms_kernel_size)

            # Log prediction tensor summaries.
            if i == 0 and logger.isEnabledFor(logging.DEBUG):
                logger.debug("[DEBUG] Prediction Check:")
                logger.debug("  len(pred) = %s", len(pred))
                if len(pred) > 0:
                    logger.debug("  pred[0] keys = %s", list(pred[0].keys()))
                    logger.debug("  pred[0]['j2d'].shape = %s", pred[0]['j2d'].shape if 'j2d' in pred[0] else None)
                    logger.debug("  pred[0]['v3d'].shape = %s", pred[0]['v3d'].shape if 'v3d' in pred[0] else None)
                    logger.debug(
                        "  pred[0]['transl_pelvis'] = %s",
                        summarize_tensor(pred[0].get('transl_pelvis', None)),
                    )

            # Match predictions to ground truth within each image.
            if gt is None:
                gt_batch_idx = np.empty(0, dtype=np.int64)
            else:
                if data.dataset.name == 'agora':
                    kp2d_gts_all, valid_mask_all, valid_gts_all = self._get_agora_matching_inputs(gt)
                else:
                    kp2d_gts_all = gt['j2d'].detach().cpu().numpy()
                    valid_mask_all = np.ones_like(kp2d_gts_all[..., 0], dtype=np.bool_)
                    valid_gts_all = None
                if bool(getattr(self.model, 'smpl_body_only', False)):
                    kp2d_gts_all = kp2d_gts_all[:, :22]
                    valid_mask_all = valid_mask_all[:, :22]

                if 'batch_idx' in gt:
                    gt_batch_idx = gt['batch_idx'].detach().cpu().numpy().astype(np.int64)
                else:
                    gt_batch_idx = np.zeros((kp2d_gts_all.shape[0],), dtype=np.int64)

            pred_batch_idx = []
            for hum in pred:
                batch_idx = hum.get('batch_idx', 0)
                if isinstance(batch_idx, torch.Tensor):
                    batch_idx = int(batch_idx.detach().item())
                else:
                    batch_idx = int(batch_idx)
                pred_batch_idx.append(batch_idx)

            bestMatch = []
            for img_idx in range(int(x.shape[0])):
                gt_sel = np.where(gt_batch_idx == img_idx)[0]
                local_pred_indices = [pid for pid, bidx in enumerate(pred_batch_idx) if bidx == img_idx]

                if len(gt_sel) == 0:
                    # No GT in this image: every prediction is counted as false positive.
                    diag_batches += 1
                    diag_raw_pred += len(local_pred_indices)
                    diag_fp += len(local_pred_indices)
                    fp += len(local_pred_indices)
                    continue

                kp2d_gts = kp2d_gts_all[gt_sel]
                valid_mask = valid_mask_all[gt_sel]
                valid_gts = valid_gts_all[gt_sel] if valid_gts_all is not None else None
                valid_gt_count = int(valid_gts.sum()) if valid_gts is not None else len(kp2d_gts)

                diag_batches += 1
                diag_raw_gt += len(kp2d_gts)
                diag_valid_gt += valid_gt_count
                diag_raw_pred += len(local_pred_indices)

                # Check NaN/Inf in local-image predictions only.
                valid_preds = []
                valid_pred_indices = []
                invalid_pred_indices = []
                for pid in local_pred_indices:
                    hum = pred[pid]
                    j2d = hum['j2d'].detach().cpu().numpy()
                    j2d = j2d[:kp2d_gts.shape[1]]
                    if np.isnan(j2d).any() or np.isinf(j2d).any():
                        logger.warning(f"[WARNING] Prediction {pid} contains NaN/Inf in j2d, skipping")
                        invalid_pred_indices.append(pid)
                        continue
                    valid_preds.append(j2d)
                    valid_pred_indices.append(pid)

                if len(valid_preds) == 0:
                    diag_misses += valid_gt_count
                    diag_fp += len(invalid_pred_indices)
                    miss += valid_gt_count
                    fp += len(invalid_pred_indices)
                    count += valid_gt_count
                    continue

                kp2d_preds = np.asarray(valid_preds)
                diag_valid_pred += len(kp2d_preds)
                bestMatch_local, falsePositives_local, misses = match_2d_greedy(
                    kp2d_preds,
                    kp2d_gts,
                    valid_mask,
                    iou_thresh=0.1,  # AGORA matching threshold.
                    valid=valid_gts,
                )

                # Map local ids back to global ids used by gt/pred tensors.
                bestMatch_img = [
                    (int(valid_pred_indices[pid]), int(gt_sel[gid]))
                    for pid, gid in bestMatch_local
                ]
                falsePositives = [int(valid_pred_indices[pid]) for pid in falsePositives_local]
                falsePositives.extend(int(pid) for pid in invalid_pred_indices)
                falsePositives.sort()

                diag_matches += len(bestMatch_img)
                diag_misses += len(misses)
                diag_fp += len(falsePositives)

                # Log the first image matching summary.
                if i == 0 and img_idx == 0 and logger.isEnabledFor(logging.DEBUG):
                    logger.debug("[DEBUG] Matching Check:")
                    logger.debug("  kp2d_gts.shape = %s (ngt, njoints, 2)", kp2d_gts.shape)
                    logger.debug("  kp2d_preds.shape = %s (npred, njoints, 2)", kp2d_preds.shape)
                    logger.debug("  len(bestMatch) = %s", len(bestMatch_img))
                    logger.debug("  len(falsePositives) = %s", len(falsePositives))
                    logger.debug("  len(misses) = %s", len(misses))
                    if len(bestMatch_img) > 0:
                        logger.debug("  bestMatch[:5] = %s", bestMatch_img[:5])
                    if data.dataset.name == 'agora':
                        self._log_agora_matching_diag(
                            kp2d_gts=kp2d_gts,
                            kp2d_preds=kp2d_preds,
                            valid_gts=valid_gts,
                            bestMatch=bestMatch_local,
                            falsePositives=falsePositives_local,
                            misses=misses,
                        )

                # detection metrics
                count += valid_gt_count
                miss += len(misses)
                fp += len(falsePositives)
                bestMatch.extend(bestMatch_img)

            # Initialize the H36M joint regressor before the 3DPW matching loop.

            

            if data.dataset.name == '3dpw' and not hasattr(self, 'J_regressor_h36m'):
                self.J_regressor_h36m = torch.Tensor(np.load('checkpoints/smpl/J_regressor_h36m.npy')).to(self.device)
                self.H36M_TO_J17 = [6, 5, 4, 1, 2, 3, 16, 15, 14, 11, 12, 13, 8, 10, 0, 7, 9]
                self.H36M_TO_J14 = self.H36M_TO_J17[:14]

            # 3d metrics
            if len(bestMatch) > 0:
                for (pid, gid) in bestMatch:
                    # gt mesh centerex around pelvis
                    v3d = gt['v3d'][gid]
                    pelvis = gt['transl_pelvis'][gid].reshape(1,3)
                    v3d_ctx = v3d - pelvis

                    # pred mesh centerex around pelvis
                    v3d_hat = pred[pid]['v3d']
                    pelvis_hat = pred[pid]['transl_pelvis'].reshape(1,3)
                    v3d_hat_ctx = v3d_hat - pelvis_hat

                    # Move SMPL-X predictions to SMPL when GT uses the SMPL
                    # topology. External SMPL baselines already have 6890
                    # vertices and must not be converted a second time.
                    if v3d_ctx.shape[0] == 6890 and v3d_hat_ctx.shape[0] != 6890:
                       v3d_hat_ctx = (self.smplx2smpl_regressor @ v3d_hat_ctx)
                    # Convert SMPL-X ground truth to the topology of body-only SMPL predictions.

                    

                    elif (
                        v3d_ctx.shape[0] == 10475
                        and v3d_hat_ctx.shape[0] == 6890
                        and bool(getattr(self.model, 'smpl_body_only', False))
                    ):
                       v3d_ctx = (self.smplx2smpl_regressor @ v3d_ctx)

                    # Per-Vertex Error
                    pve = ((torch.sqrt(((v3d_ctx - v3d_hat_ctx) ** 2).sum(-1))) * 1000).mean()
                    meters['pve'].update(pve.item())

                    # Procrustes-Aligned PVE
                    (R,t,s) = roma.rigid_points_registration(v3d_hat_ctx, v3d_ctx, compute_scaling=True)
                    pa_v3d_hat_ctx = s * (R.reshape(1,3,3) @ v3d_hat_ctx.reshape(-1,3,1)).reshape(-1,3) + t
                    pa_pve = ((torch.sqrt(((v3d_ctx - pa_v3d_hat_ctx) ** 2).sum(-1))) * 1000).mean()
                    meters['pa_pve'].update(pa_pve.item())

                    # Compute SMPL-X part metrics using the loaded vertex subsets.
                    self._update_smplx_part_metrics(
                        meters,
                        v3d_gt_ctx=v3d_ctx,
                        v3d_pred_ctx=v3d_hat_ctx,
                        pa_v3d_pred_ctx=pa_v3d_hat_ctx,
                        v3d_gt_raw=v3d,
                        v3d_pred_raw=pred[pid].get('v3d'),
                        j3d_gt=gt['j3d'][gid] if 'j3d' in gt else None,
                        j3d_pred=pred[pid].get('j3d'),
                    )

                    # B-MPJPE and B-PVE for AGORA (body joints from SMPL-X)
                    if data.dataset.name == 'agora':
                        # SMPL-X has 22 body joints, 15 LH, 15 RH, 51 face = 103 total
                        n_body_joints = 22
                        j3d_gt = gt['j3d'][gid, :n_body_joints].reshape(-1, 3)
                        j3d_pred = pred[pid]['j3d'][:n_body_joints].reshape(-1, 3)
                        pelvis_gt = self._agora_body_pelvis(j3d_gt)
                        pelvis_pred = self._agora_body_pelvis(j3d_pred)

                        # Official AGORA body metrics align by the hip-midpoint pelvis.
                        j3d_gt_ctx = j3d_gt - pelvis_gt
                        j3d_pred_ctx = j3d_pred - pelvis_pred

                        # B-MPJPE (body joints only, pelvis aligned)
                        b_mpjpe = ((torch.sqrt(((j3d_gt_ctx - j3d_pred_ctx) ** 2).sum(-1))) * 1000).mean()
                        meters['b_mpjpe'].update(b_mpjpe.item())

                        # Compute B-PVE over the loaded SMPL-X body vertex subset.
                        if self.agora_body_verts_idx is not None and v3d.shape[0] == 10475 and pred[pid]['v3d'].shape[0] == 10475:
                            v3d_body = v3d[self.agora_body_verts_idx] - pelvis_gt
                            v3d_hat_body = pred[pid]['v3d'][self.agora_body_verts_idx] - pelvis_pred
                            b_pve = self._mean_vertex_error_mm(v3d_body, v3d_hat_body)
                            meters['b_pve'].update(b_pve.item())

                    # MPJPE for 3DPW only
                    if data.dataset.name == '3dpw':
                        # H36m joints
                        h36m = self.J_regressor_h36m @ v3d_ctx
                        h36m_hat = self.J_regressor_h36m @ v3d_hat_ctx

                        # center around h36m-pelvis
                        h36m_ctx = h36m - h36m[[0]]
                        h36m_hat_ctx = h36m_hat - h36m_hat[[0]]

                        # 14 joints only
                        h36m_ctx = h36m_ctx[self.H36M_TO_J14]
                        h36m_hat_ctx = h36m_hat_ctx[self.H36M_TO_J14]

                        # 17 joints only

                        

                        # MPJPE
                        mpjpe = ((torch.sqrt(((h36m_ctx - h36m_hat_ctx) ** 2).sum(-1))) * 1000).mean()
                        meters['mpjpe'].update(mpjpe.item())

                        # PA-MPJPE
                        (R,t,s) = roma.rigid_points_registration(h36m_hat_ctx, h36m_ctx, compute_scaling=True)
                        pa_h36m_hat_ctx = s * (R.reshape(1,3,3) @ h36m_hat_ctx.reshape(-1,3,1)).reshape(-1,3) + t
                        pa_mpjpe = ((torch.sqrt(((h36m_ctx - pa_h36m_hat_ctx) ** 2).sum(-1))) * 1000).mean()
                        meters['pa_mpjpe'].update(pa_mpjpe.item())

            # log
            if log_enabled and i % self.args.log_freq == 0:
                precision, recall, f1_score = compute_prf1(count, miss, fp)
                errors = {name: f"{meter.avg:.1f}" if meter.count else "n/a" for name, meter in meters.items()}
                if data.dataset.name == '3dpw':
                    logger.info(f"i={i} - Recall={recall:.1f} - PVE={errors['pve']} - PA-PVE={errors['pa_pve']} - MPJPE={errors['mpjpe']} - PA-MPJPE={errors['pa_mpjpe']}")
                elif data.dataset.name == 'agora':
                    logger.info(f"i={i} - Recall={recall:.1f} - PVE={errors['pve']} - PA-PVE={errors['pa_pve']} - B-MPJPE={errors['b_mpjpe']} - B-PVE={errors['b_pve']} - F1={f1_score:.3f}")
                elif data.dataset.name == 'bedlam':
                    log_line = f"i={i} - F1={f1_score/100.0:.3f} - FullBody-MVE={errors['pve']}"
                    if meters['body_mve'].count > 0:
                        log_line += f" - Body-MVE={meters['body_mve'].avg:.1f}"
                    if meters['face_mve'].count > 0:
                        log_line += f" - Face-MVE={meters['face_mve'].avg:.1f}"
                    if meters['lhand_mve'].count > 0:
                        log_line += f" - LHand-MVE={meters['lhand_mve'].avg:.1f}"
                    if meters['rhand_mve'].count > 0:
                        log_line += f" - RHand-MVE={meters['rhand_mve'].avg:.1f}"
                    logger.info(log_line)
                elif data.dataset.name == 'ehf':
                    log_line = f"i={i} - PVE-All={errors['pve']} - PA-PVE-All={errors['pa_pve']}"
                    if meters['hand_mve'].count > 0:
                        log_line += f" - PVE-Hands={meters['hand_mve'].avg:.1f}"
                    if meters['face_mve'].count > 0:
                        log_line += f" - PVE-Face={meters['face_mve'].avg:.1f}"
                    if meters['pa_hand_mve'].count > 0:
                        log_line += f" - PA-PVE-Hands={meters['pa_hand_mve'].avg:.1f}"
                    if meters['pa_face_mve'].count > 0:
                        log_line += f" - PA-PVE-Face={meters['pa_face_mve'].avg:.1f}"
                    logger.info(log_line)
                else:
                    logger.info(f"i={i} - Recall={recall:.1f} - PVE={errors['pve']} - PA-PVE={errors['pa_pve']}")
                sys.stdout.flush()

            # Render evaluation visualizations when enabled.
            max_visu = max(0, int(getattr(self.args, 'visu_to_save', 0)))
            if gt is not None and log_enabled and save_visu and max_visu > 0 and i < max_visu:
                try:
                    # image
                    img_array = denormalize_rgb(x[0].cpu().numpy())
                    focal = gt['K'][0,[0,1],[0,1]].cpu().numpy()
                    princpt = gt['K'][0,[0,1],[-1,-1]].cpu().numpy()

                    # gt
                    gt_verts, gt_faces = [], []
                    for j in range(len(gt['v3d'])):
                        gt_verts.append(gt['v3d'][j].cpu().numpy().reshape(-1,3))
                        gt_faces.append(self.smplx_neutral_11.faces if gt['v3d'][j].shape[0] == 10475 else self.smpl_male_10.faces)
                    gt_rend_array = render_meshes(img_array.copy(), 
                                                    gt_verts, 
                                                    gt_faces,
                                                    {'focal': focal, 'princpt': princpt})

                    # pred
                    pred_verts, pred_faces = [], []
                    for j in range(len(pred)):
                        pred_verts.append(pred[j]['v3d'].cpu().numpy().reshape(-1,3))
                        pred_faces.append(self.smplx_neutral_11.faces)
                    pred_rend_array = render_meshes(img_array.copy(), 
                                                    pred_verts, 
                                                    pred_faces,
                                                    {'focal': focal, 'princpt': princpt})

                    img = np.concatenate([img_array, pred_rend_array, gt_rend_array], 1)
                    os.makedirs(self.args.visu_dir, exist_ok=True)
                    Image.fromarray(img).save(os.path.join(self.args.visu_dir, f"img_epoch{self.current_epoch:04d}_{data.dataset.name}_{i:04d}.jpg"))
                except Exception as exc:
                    logger.warning(f"[WARNING] Validation visualization failed at batch {i}: {exc}")

        # final metrics
        if distributed and dist.is_initialized():
            self._aggregate_eval_meters(meters)
            (
                count,
                miss,
                fp,
                diag_batches,
                diag_raw_gt,
                diag_valid_gt,
                diag_raw_pred,
                diag_valid_pred,
                diag_matches,
                diag_misses,
                diag_fp,
            ) = self._aggregate_eval_counts(
                count,
                miss,
                fp,
                diag_batches,
                diag_raw_gt,
                diag_valid_gt,
                diag_raw_pred,
                diag_valid_pred,
                diag_matches,
                diag_misses,
                diag_fp,
            )

        if log_enabled:
            logger.info(f"{log_prefix}***EVAL METRICS - {data.dataset.name}-{data.dataset.split}-{data.dataset.subsample}***")
        precision, recall, f1_score= compute_prf1(count, miss, fp)
        meters['precision'].update(precision)
        meters['recall'].update(recall)
        meters['f1_score'].update(f1_score)

        # NMJE and NMVE for AGORA (F1-normalized metrics)
        if data.dataset.name == 'agora':
            f1_fraction = f1_score / 100.0
            if f1_fraction > 0 and meters['b_mpjpe'].count > 0:
                meters['nmje'].update(meters['b_mpjpe'].avg / f1_fraction)
            if f1_fraction > 0 and meters['b_pve'].count > 0:
                meters['nmve'].update(meters['b_pve'].avg / f1_fraction)

        if self.writer is not None:
            for k, v in meters.items():
                if v.count > 0:
                    self.writer.add_scalar(f"{data.dataset.name}-{data.dataset.split}-{data.dataset.subsample}/{k}", v.avg, self.current_iter)
            self.writer.flush()
        if log_enabled:
            for k, v in meters.items():
                if v.count > 0:
                    logger.info(f"{log_prefix}    - {k}: {v.avg:.1f}")
                else:
                    logger.info(f"{log_prefix}    - {k}: n/a")
        if log_enabled and data.dataset.name == 'agora' and diag_batches > 0:
            logger.info(
                f"{log_prefix}[EVAL-DIAG][AGORA] "
                f"batches={diag_batches}, raw_gt={diag_raw_gt}, valid_gt={diag_valid_gt}, "
                f"raw_pred={diag_raw_pred}, valid_pred={diag_valid_pred}, matches={diag_matches}, "
                f"misses={diag_misses}, fp={diag_fp}, "
                f"avg_valid_gt/img={diag_valid_gt/diag_batches:.2f}, "
                f"avg_valid_pred/img={diag_valid_pred/diag_batches:.2f}, "
                f"fp_per_img={diag_fp/diag_batches:.2f}, "
                f"fp_per_valid_gt={(diag_fp/max(1, diag_valid_gt)):.3f}, "
                f"match_rate={(diag_matches/max(1, diag_valid_gt))*100.0:.2f}%"
            )
        if log_enabled:
            sys.stdout.flush()
        eval_result = {
            'dataset_name': data.dataset.name,
            'split': data.dataset.split,
            'subsample': data.dataset.subsample,
        }
        for k, v in meters.items():
            eval_result[k] = float(v.avg) if v.count > 0 else None
            eval_result[f'{k}_count'] = int(v.count)
        if eval_result['precision_count'] > 0:
            eval_result['precision_01'] = eval_result['precision'] / 100.0
        if eval_result['recall_count'] > 0:
            eval_result['recall_01'] = eval_result['recall'] / 100.0
        if eval_result['f1_score_count'] > 0:
            eval_result['f1_score_01'] = eval_result['f1_score'] / 100.0
        eval_result['fullbody_mve'] = eval_result['pve']
        eval_result['fullbody_mve_count'] = eval_result['pve_count']
        return eval_result

    def _resolve_final_eval_checkpoint(self):
        requested = str(getattr(self.args, 'final_eval_checkpoint', 'best_overall')).strip()
        if requested.lower() in {'', 'auto', 'best_overall', 'overall'}:
            return self._resolve_existing_checkpoint_path('best_overall')
        if requested.lower() == 'current':
            return None
        if os.path.isabs(requested):
            return requested
        if os.path.sep in requested:
            return requested
        return os.path.join(self.args.ckpt_dir, requested)

    def _load_final_eval_checkpoint(self):
        ckpt_path = self._resolve_final_eval_checkpoint()
        if ckpt_path is None:
            if self.is_main:
                logger.info("[FINAL-FULL-EVAL] Using current in-memory model weights.")
            return None

        if dist.is_initialized():
            dist.barrier()

        if not os.path.isfile(ckpt_path):
            if self.is_main:
                logger.warning(
                    f"[FINAL-FULL-EVAL] Checkpoint not found: {ckpt_path}. "
                    "Using current in-memory model weights."
                )
            return None

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        validate_checkpoint_config(ckpt, self.args)
        load_log = load_model_state(self.model, checkpoint_state(ckpt))

        if isinstance(ckpt, dict):
            self.best_pve = ckpt.get('best_pve', self.best_pve)
            self.best_agora_nmve = ckpt.get('best_agora_nmve', self.best_agora_nmve)
            self.best_metrics = ckpt.get('best_metrics', self.best_metrics)
            self.best_overall_score = ckpt.get('best_overall_score', self.best_overall_score)
            self.best_overall_metrics = ckpt.get('best_overall_metrics', self.best_overall_metrics)
            self.overall_metric_references = ckpt.get(
                'overall_metric_references',
                self.overall_metric_references,
            )

        if self.is_main:
            best_epoch = None
            if isinstance(ckpt, dict):
                best_epoch = ckpt.get('best_overall_metrics', {}).get('epoch', None)
            epoch_part = f", best_epoch={best_epoch}" if best_epoch is not None else ""
            logger.info(
                f"[FINAL-FULL-EVAL] Loaded checkpoint for final evaluation: {ckpt_path}"
                f"{epoch_part}; load={load_log}"
            )
        return ckpt_path

    def _build_final_eval_loader(self, dataset_name, split, n, subsample, global_batch_size, seed_offset):
        dataset = build_single_dataset(
            dataset_name=dataset_name,
            split=split,
            training=False,
            img_size=self.args.img_size,
            subsample=subsample,
            n=n,
            args=self.args,
            n_iter=None,
        )

        world_size = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        sampler = DistributedEvalSampler(dataset, num_replicas=world_size, rank=rank) if dist.is_initialized() else None

        global_batch_size = max(1, int(global_batch_size))
        per_rank_batch_size = max(1, int(math.ceil(global_batch_size / float(world_size))))
        num_workers = int(getattr(self.args, 'final_eval_num_workers', -1))
        if num_workers < 0:
            num_workers = int(getattr(self.args, 'eval_num_workers', 0))
            if num_workers <= 0:
                num_workers = int(getattr(self.args, 'num_workers', 0))
        num_workers = max(0, num_workers)

        generator = torch.Generator()
        generator.manual_seed(int(getattr(self.args, 'seed', 3407)) + 5000 + int(seed_offset))
        loader = DataLoader(
            dataset,
            batch_size=per_rank_batch_size,
            num_workers=num_workers,
            shuffle=False,
            drop_last=False,
            collate_fn=safe_collate_fn,
            sampler=sampler,
            worker_init_fn=seed_worker,
            generator=generator,
        )
        return loader, per_rank_batch_size, len(dataset), len(sampler) if sampler is not None else len(dataset)

    def run_final_full_evaluation(self):
        if int(getattr(self.args, 'final_full_eval', 1)) != 1:
            if self.is_main:
                logger.info("[FINAL-FULL-EVAL] Disabled by final_full_eval=0.")
            return []

        if dist.is_initialized():
            dist.barrier()

        ckpt_path = self._load_final_eval_checkpoint()

        if dist.is_initialized():
            dist.barrier()

        final_data = [str(v) for v in ensure_list(getattr(
            self.args,
            'final_eval_data',
            ['BEDLAM', 'AGORA', 'EHF', 'THREEDPW'],
        ))]
        final_split = normalize_sequence_arg(
            getattr(self.args, 'final_eval_split', ['validation', 'val', 'test', 'test']),
            len(final_data),
            'final_eval_split',
            str,
            allow_broadcast=False,
        )
        final_n = normalize_sequence_arg(
            getattr(self.args, 'final_eval_n', -1),
            len(final_data),
            'final_eval_n',
            int,
            allow_broadcast=True,
        )
        final_subsample = normalize_sequence_arg(
            getattr(self.args, 'final_eval_subsample', 1),
            len(final_data),
            'final_eval_subsample',
            int,
            allow_broadcast=True,
        )
        final_batch_size = normalize_sequence_arg(
            getattr(self.args, 'final_eval_batch_size', [80, 32, 64, 48]),
            len(final_data),
            'final_eval_batch_size',
            int,
            allow_broadcast=False,
        )

        if any(v <= 0 for v in final_subsample):
            raise ValueError(f"final_eval_subsample values must be > 0, got {final_subsample}")
        if any(v <= 0 for v in final_batch_size):
            raise ValueError(f"final_eval_batch_size values must be > 0, got {final_batch_size}")

        world_size = dist.get_world_size() if dist.is_initialized() else 1
        if self.is_main:
            logger.info("=" * 72)
            logger.info(
                "[FINAL-FULL-EVAL] Starting full validation before exit. "
                f"checkpoint={ckpt_path if ckpt_path is not None else 'current'}, "
                f"distributed={dist.is_initialized()}, world_size={world_size}"
            )
            logger.info(
                "[FINAL-FULL-EVAL] Datasets: "
                + ", ".join(
                    f"{name}/{split}(global_bs={bs}, n={n}, subsample={sub})"
                    for name, split, bs, n, sub in zip(final_data, final_split, final_batch_size, final_n, final_subsample)
                )
            )

        final_results = []
        start_time = time.time()
        for idx, (dataset_name, split, n, subsample, global_bs) in enumerate(
            zip(final_data, final_split, final_n, final_subsample, final_batch_size)
        ):
            loader, per_rank_bs, dataset_len, local_len = self._build_final_eval_loader(
                dataset_name=dataset_name,
                split=split,
                n=n,
                subsample=subsample,
                global_batch_size=global_bs,
                seed_offset=idx,
            )
            if self.is_main:
                logger.info(
                    f"[FINAL-FULL-EVAL] Built {loader.dataset.name}-{loader.dataset.split}: "
                    f"images={dataset_len}, local_images={local_len}, "
                    f"global_batch_size={global_bs}, per_rank_batch_size={per_rank_bs}"
                )

            eval_result = self.evaluate(
                loader,
                save_visu=False,
                distributed=dist.is_initialized(),
                log_prefix="[FINAL-FULL-EVAL] ",
            )
            metric_name, metric_value = self._get_selection_metric(eval_result)
            eval_result['selection_metric_name'] = metric_name
            eval_result['selection_metric_value'] = metric_value
            final_results.append(eval_result)

            if self.is_main:
                msg = f"[FINAL-FULL-EVAL] Result - {self._format_eval_result(eval_result)}"
                logger.info(msg)
                print(msg)

        final_overall = self._compute_overall_score(final_results, update_references=False)
        if self.is_main:
            if final_overall is not None:
                msg = f"[FINAL-FULL-EVAL] Result - {self._format_overall_result(final_overall)}"
                logger.info(msg)
                print(msg)
            else:
                logger.warning("[FINAL-FULL-EVAL] Overall score unavailable for final full validation.")
            logger.info(f"[FINAL-FULL-EVAL] Finished in {(time.time() - start_time) / 60.0:.1f} minutes.")
            logger.info("=" * 72)

        if self.writer is not None:
            for eval_result in final_results:
                ds = eval_result['dataset_name']
                for k, v in eval_result.items():
                    if k.endswith('_count') or not isinstance(v, (float, int)):
                        continue
                    self.writer.add_scalar(f"final-full/{ds}/{k}", float(v), self.current_iter)
            if final_overall is not None:
                self.writer.add_scalar("final-full/overall/score", final_overall['overall_score'], self.current_iter)
            self.writer.flush()

        if dist.is_initialized():
            dist.barrier()
        return final_results

def main(args):
    # Setup distributed training
    rank, world_size, local_rank = setup_distributed(args)
    effective_world_size = world_size if world_size > 0 else 1

    # Set device
    if local_rank >= 0:
        device = torch.device(f'cuda:{local_rank}')
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Reproducibility
    base_seed = int(getattr(args, 'seed', 3407))
    rank_seed = base_seed + int(max(rank, 0))
    deterministic = bool(getattr(args, 'deterministic', 0))
    set_random_seed(rank_seed, deterministic=deterministic)
    if is_main_process(rank):
        print(f"Random seed: base={base_seed}, deterministic={int(deterministic)}")

    model = Model(**vars(args))
    model = model.to(device)

    # Load from a pretrained model
    if args.pretrained is not None and os.path.isfile(args.pretrained):
        if is_main_process(rank):
            print(f"Loading weights from {args.pretrained}")
        ckpt = torch.load(args.pretrained, map_location=device, weights_only=False)
        state_dict = checkpoint_state(ckpt)
        if args.eval_only:
            validate_checkpoint_config(ckpt, args)
            log = load_model_state(model, state_dict)
            expanded_keys, skipped_mismatch, unexpected_keys = [], [], []
        else:
            log, expanded_keys, skipped_mismatch, unexpected_keys = load_pretrained_flexible(
                model, state_dict, args, checkpoint=ckpt
            )
        if is_main_process(rank):
            print(f"{log}")
            if expanded_keys:
                print("Expanded/initialized detection checkpoint tensors:")
                for item in expanded_keys:
                    if len(item) == 3:
                        key, old_shape, new_shape = item
                        print(f"  {key}: {old_shape} -> {new_shape}")
                    else:
                        key, src_key, old_shape, new_shape = item
                        print(f"  {key}: initialized from {src_key} {old_shape} -> {new_shape}")
            if skipped_mismatch:
                print("Skipped checkpoint tensors with incompatible shapes:")
                for key, old_shape, new_shape in skipped_mismatch[:20]:
                    print(f"  {key}: checkpoint {old_shape}, model {new_shape}")
                if len(skipped_mismatch) > 20:
                    print(f"  ... and {len(skipped_mismatch) - 20} more")
            if unexpected_keys:
                print(f"Skipped {len(unexpected_keys)} unexpected checkpoint tensors.")


    # Wrap model with DDP
    if dist.is_initialized():
        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=bool(getattr(args, 'ddp_find_unused_parameters', 1)),
        )

    optimizer = torch.optim.Adam(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.learning_rate,
    )

    # Linear warm-up followed by cosine decay to min_learning_rate.
    def lr_lambda(current_step):
        warmup_steps = int(args.warmup_epochs * args.n_iters_per_epoch)
        total_steps = int(args.max_iter)
        base_lr = float(args.learning_rate)
        min_lr = float(max(0.0, getattr(args, 'min_learning_rate', 0.0)))

        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))

        if total_steps <= warmup_steps:
            return 1.0
        progress = (current_step - warmup_steps) / float(total_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        if base_lr <= 0:
            return cosine
        min_ratio = min_lr / base_lr if min_lr > 0 else 0.0
        return min_ratio + (1.0 - min_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Resume from checkpoint (restores epoch, iter, optimizer, scheduler)
    start_epoch = 0
    start_iter = 0
    resume_best_pve = float('inf')
    resume_best_agora_nmve = float('inf')
    resume_best_metrics = {}
    resume_best_overall_score = float('inf')
    resume_best_overall_metrics = {}
    resume_overall_metric_references = {}
    resume_scaler_state = None
    if args.resume is not None and os.path.isfile(args.resume):
        if is_main_process(rank):
            print(f"Resuming from checkpoint: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        required = {'epoch', 'model_state_dict', 'optimizer_state_dict', 'scheduler_state_dict'}
        if not isinstance(ckpt, dict) or not required.issubset(ckpt):
            raise ValueError('--resume requires a complete training checkpoint.')
        validate_checkpoint_config(ckpt, args)
        log = load_model_state(model, checkpoint_state(ckpt))
        if is_main_process(rank):
            print(f"  Model load: {log}")

        # Restore optimizer and scheduler states stored in the checkpoint.
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        if is_main_process(rank):
            print("  Loaded optimizer and scheduler state")

        start_epoch = ckpt['epoch'] + 1  # Start from next epoch
        start_iter = ckpt.get('iter', 0) + 1
        resume_best_pve = ckpt.get('best_pve', float('inf'))
        resume_best_agora_nmve = ckpt.get('best_agora_nmve', float('inf'))
        resume_best_metrics = ckpt.get('best_metrics', {})
        resume_best_overall_score = ckpt.get('best_overall_score', float('inf'))
        resume_best_overall_metrics = ckpt.get('best_overall_metrics', {})
        resume_overall_metric_references = ckpt.get('overall_metric_references', {})
        resume_scaler_state = ckpt.get('scaler_state_dict', None)
        if is_main_process(rank):
            print(f"  Resuming from epoch {ckpt['epoch']} -> {start_epoch}, iter {ckpt.get('iter', 0)} -> {start_iter}")
            if resume_best_pve < float('inf'):
                print(f"  Loaded best PVE from checkpoint: {resume_best_pve:.2f}")
            if resume_best_agora_nmve < float('inf'):
                print(f"  Loaded best AGORA NMVE from checkpoint: {resume_best_agora_nmve:.2f}")
            if resume_best_overall_score < float('inf'):
                print(f"  Loaded best overall score from checkpoint: {resume_best_overall_score:.4f}")

    loss = Loss(args)

    trainer = Trainer(
        model=model,
        loss=loss,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        args=args,
        best_val=resume_best_pve,
        rank=rank
    )

    # Set start epoch and iter for resuming
    trainer.current_epoch = start_epoch
    trainer.current_iter = start_iter
    trainer.best_agora_nmve = resume_best_agora_nmve
    trainer.best_metrics = resume_best_metrics
    trainer.best_overall_score = resume_best_overall_score
    trainer.best_overall_metrics = resume_best_overall_metrics
    trainer.overall_metric_references = resume_overall_metric_references
    if resume_scaler_state is not None:
        trainer.scaler.load_state_dict(resume_scaler_state)

    if is_main_process(rank):
        print()
        print(f"ARGS: {trainer.args}")
        print(f"LOG_DIR: {trainer.args.log_dir}")
        print(f"Distributed: rank={rank}, world_size={world_size}")
        print()

    l_val_data = []
    assert len(args.val_split) == len(args.val_data) == len(args.val_subsample)
    for i in range(len(args.val_data)):
        val_dataset = build_single_dataset(
            dataset_name=args.val_data[i],
            split=f"{args.val_split[i]}",
            training=False,
            img_size=args.img_size,
            subsample=args.val_subsample[i],
            n=args.val_n[i],
            args=args,
            n_iter=None,
        )

        # Validation runs on main process only in fit(); do not shard val set across ranks.
        val_sampler = None
        eval_batch_size = max(1, int(getattr(args, 'eval_batch_size', 1)))
        eval_num_workers = max(0, int(getattr(args, 'eval_num_workers', 0)))

        val_gen = torch.Generator()
        val_gen.manual_seed(rank_seed + 2000 + i)
        val_data = DataLoader(val_dataset,
                            batch_size=eval_batch_size,
                            num_workers=eval_num_workers,
                            shuffle=False,
                            drop_last=False,
                            collate_fn=safe_collate_fn,
                            sampler=val_sampler,
                            worker_init_fn=seed_worker,
                            generator=val_gen,
                            )
        l_val_data.append(val_data)

    if args.eval_only:
        save_val_visu = bool(getattr(args, 'save_val_visu', 0))
        for val_data in l_val_data: 
            trainer.evaluate(val_data, save_visu=save_val_visu)
    else:
        train_dataset = build_train_dataset(args, effective_world_size, rank=rank)

        # Use DistributedSampler for DDP
        if dist.is_initialized() and not isinstance(train_dataset, MixedDataset):
            train_sampler = DistributedSampler(train_dataset, shuffle=True)
            shuffle = False
        else:
            train_sampler = None
            shuffle = False if isinstance(train_dataset, MixedDataset) else True

        train_gen = torch.Generator()
        train_gen.manual_seed(rank_seed + 1000)
        train_data = DataLoader(train_dataset,
                              batch_size=args.batch_size,
                              num_workers=args.num_workers,
                              shuffle=shuffle,
                              drop_last=True,
                              collate_fn=safe_collate_fn,
                              sampler=train_sampler,
                              worker_init_fn=seed_worker,
                              generator=train_gen,
                              )

        trainer.fit(train_data, l_val_data)

    # Cleanup
    cleanup_distributed()


def load_config(config_path):
    """Load YAML config file and return as flat dict."""
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)
    return cfg if cfg is not None else {}


def _initialize_multi_entry_from_single_entry(model, state_dict, filtered_state):
    """Seed multi-entry detection heads from a single-entry baseline checkpoint."""
    if not bool(getattr(model, 'multi_entry_detection', False)):
        return []

    model_state = model.state_dict()
    initialized = []
    direct_pairs = [
        ('mlp_classif.0.weight', 'mlp_classif_multi.0.weight'),
        ('mlp_classif.0.bias', 'mlp_classif_multi.0.bias'),
        ('mlp_offset.0.weight', 'mlp_offset_multi.0.weight'),
        ('mlp_offset.0.bias', 'mlp_offset_multi.0.bias'),
    ]
    for src_key, dst_key in direct_pairs:
        if dst_key in filtered_state or src_key not in state_dict or dst_key not in model_state:
            continue
        if tuple(state_dict[src_key].shape) == tuple(model_state[dst_key].shape):
            filtered_state[dst_key] = state_dict[src_key]
            initialized.append((dst_key, src_key, tuple(state_dict[src_key].shape), tuple(model_state[dst_key].shape)))

    src_key = 'mlp_classif.2.weight'
    dst_key = 'mlp_classif_multi.2.weight'
    if dst_key not in filtered_state and src_key in state_dict and dst_key in model_state:
        src = state_dict[src_key]
        dst = model_state[dst_key].clone()
        if src.ndim == 2 and src.shape[0] == 1 and dst.ndim == 2 and src.shape[1] == dst.shape[1]:
            dst.copy_(src.expand_as(dst))
            filtered_state[dst_key] = dst
            initialized.append((dst_key, src_key, tuple(src.shape), tuple(dst.shape)))

    src_key = 'mlp_classif.2.bias'
    dst_key = 'mlp_classif_multi.2.bias'
    if dst_key not in filtered_state and src_key in state_dict and dst_key in model_state:
        src = state_dict[src_key]
        dst = model_state[dst_key].clone()
        if src.ndim == 1 and src.shape[0] == 1 and dst.ndim == 1:
            dst.copy_(src.expand_as(dst))
            filtered_state[dst_key] = dst
            initialized.append((dst_key, src_key, tuple(src.shape), tuple(dst.shape)))

    src_key = 'mlp_offset.2.weight'
    dst_key = 'mlp_offset_multi.2.weight'
    if dst_key not in filtered_state and src_key in state_dict and dst_key in model_state:
        src = state_dict[src_key]
        dst = model_state[dst_key].clone()
        if src.ndim == 2 and src.shape[0] == 2 and dst.ndim == 2 and src.shape[1] == dst.shape[1] and dst.shape[0] % 2 == 0:
            for start in range(0, dst.shape[0], 2):
                dst[start:start + 2].copy_(src)
            filtered_state[dst_key] = dst
            initialized.append((dst_key, src_key, tuple(src.shape), tuple(dst.shape)))

    src_key = 'mlp_offset.2.bias'
    dst_key = 'mlp_offset_multi.2.bias'
    if dst_key not in filtered_state and src_key in state_dict and dst_key in model_state:
        src = state_dict[src_key]
        dst = model_state[dst_key].clone()
        if src.ndim == 1 and src.shape[0] == 2 and dst.ndim == 1 and dst.shape[0] % 2 == 0:
            for start in range(0, dst.shape[0], 2):
                dst[start:start + 2].copy_(src)
            filtered_state[dst_key] = dst
            initialized.append((dst_key, src_key, tuple(src.shape), tuple(dst.shape)))

    return initialized


def load_pretrained_flexible(model, state_dict, args, checkpoint=None):
    """Load shared stage weights and initialize new modules and query grids."""
    state_dict = normalized_state_dict(state_dict)
    allowed_prefixes = finetune_state_options(
        checkpoint if checkpoint is not None else state_dict, args, state_dict
    )
    source_resolution = checkpoint_config(
        checkpoint if checkpoint is not None else state_dict
    ).get('img_size')
    model_state = model.state_dict()
    filtered_state = {}
    expanded_keys = []
    skipped_mismatch = []
    unexpected_keys = []
    resized_query_keys = []

    for key, value in state_dict.items():
        if key not in model_state:
            unexpected_keys.append(key)
            continue

        target_value = model_state[key]
        if tuple(value.shape) == tuple(target_value.shape):
            filtered_state[key] = value
            continue

        if source_resolution != args.img_size and key in (
            'x_attention_head.cross_queries_x', 'x_attention_head.cross_queries_y'
        ):
            source_grid_matches = value.ndim == 2 and (
                source_resolution is None or value.shape[0] == source_resolution // model.patch_size
            )
            if source_grid_matches and target_value.ndim == 2 and value.shape[1] == target_value.shape[1]:
                resized_query_keys.append(key)
                skipped_mismatch.append((key, tuple(value.shape), tuple(target_value.shape)))
                continue
        raise RuntimeError(f'Checkpoint tensor shape mismatch: {key}')

    if 'entry_type_embedding.' in allowed_prefixes:
        expanded_keys.extend(_initialize_multi_entry_from_single_entry(model, state_dict, filtered_state))
    if unexpected_keys:
        raise RuntimeError('Unexpected checkpoint tensors: ' + ', '.join(sorted(unexpected_keys)))
    log = load_model_state(
        model, filtered_state,
        allowed_missing_prefixes=allowed_prefixes,
        allowed_missing_keys=tuple(resized_query_keys),
    )
    return log, expanded_keys, skipped_mismatch, unexpected_keys


