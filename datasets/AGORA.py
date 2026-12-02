# Multi-HMR
# Copyright (c) 2024-present NAVER Corp.
# CC BY-NC-SA 4.0 license

import os
os.environ["PYOPENGL_PLATFORM"] = "egl"
os.environ['EGL_DEVICE_ID'] = '0'

import warnings
import pickle
import tempfile
import sys
import numpy as _np

# Restore pandas index module names for annotation pickle loading.

try:
    import pandas.core.indexes.numeric
except (ImportError, ModuleNotFoundError):
    import types
    import pandas
    _stub = types.ModuleType('pandas.core.indexes.numeric')
    # Map numeric index names to pandas.Index.
    _stub.Int64Index = pandas.Index
    _stub.Float64Index = pandas.Index
    _stub.UInt64Index = pandas.Index
    sys.modules['pandas.core.indexes.numeric'] = _stub

# Resolve numpy._core module names during annotation pickle loading.
# Map module names to numpy.core in NumPy 1.x environments.
try:
    import numpy._core  # noqa: F401
except (ImportError, ModuleNotFoundError):
    import numpy.core as _np_core
    sys.modules['numpy._core'] = _np_core
    for _submod in ['multiarray', 'numeric', 'umath', '_multiarray_umath']:
        try:
            _mod = __import__(f'numpy.core.{_submod}', fromlist=['*'])
            sys.modules[f'numpy._core.{_submod}'] = _mod
        except Exception:
            pass

import torch
from utils.constants import SMPLX_DIR, AGORA_DIR, ANNOT_DIR
import smplx
from tqdm import tqdm
import sys
import numpy as np
from PIL import Image, ImageOps, ImageFile
import random
from utils.image import (
    denormalize_rgb,
    normalize_rgb,
)
ImageFile.LOAD_TRUNCATED_IMAGES = True
from torch.utils.data import Dataset
import roma


def focalLength_mm2px(focalLength, dslr_sens, focalPoint):
    """Convert focal length from millimeters to pixels using the AGORA formula.

    Args:
        focalLength: Lens focal length in millimeters.
        dslr_sens: Sensor width or height in millimeters.
        focalPoint: Principal point coordinate in pixels.
    """
    focal_pixel = (focalLength / dslr_sens) * focalPoint * 2
    return focal_pixel


def unreal2cv2(points):
    """Convert Unreal Engine coordinates to OpenCV coordinates.

    Reorder axes from (x, y, z) to (y, z, x), then negate the y coordinate.
    """
    points = np.roll(points, 2, axis=-1)
    # change direction of y
    points = points * np.array([1, -1, 1])
    return points


def smpl2opencv(j3d):
    """Convert SMPL coordinates to OpenCV coordinates by negating y and z."""
    j3d = j3d * np.array([1, -1, -1])
    return j3d


def get_focal_from_filename(img_name, img_width=1280, img_height=720):
    """Select pixel focal lengths from the AGORA scene name.

    Uses the formulas in agora_evaluation/agora_evaluation/projection.py.
    """
    # Sensor dimensions in millimeters.
    dslr_sens_width = 36
    dslr_sens_height = 20.25

    # Principal point in pixels.
    cx = img_width / 2
    cy = img_height / 2

    # Select the focal length in millimeters from the scene name.
    if 'hdri' in img_name:
        focal_mm = 50
    elif 'cam00' in img_name or 'cam01' in img_name or 'cam02' in img_name or 'cam03' in img_name:
        focal_mm = 18
    elif 'ag2' in img_name:
        focal_mm = 28
    else:
        # Default focal length.
        focal_mm = 28

    # Convert focal length to pixels.
    focal_x = focalLength_mm2px(focal_mm, dslr_sens_width, cx)
    focal_y = focalLength_mm2px(focal_mm, dslr_sens_height, cy)

    return np.array([focal_x, focal_y], dtype=np.float32)


def get_camera_params_from_filename(img_name):
    """Read AGORA scene camera parameters from the image filename.

    Returns camera position in centimeters, yaw and pitch in degrees,
    and the scene3d flag. Uses the camera settings in
    agora_evaluation/agora_evaluation/projection.py.
    """
    if 'hdri' in img_name:
        camPosWorld = np.array([0, 0, 170], dtype=np.float32)
        camYaw = 0
        camPitch = 0
        scene3d = False
    elif 'cam00' in img_name:
        camPosWorld = np.array([400, -275, 265], dtype=np.float32)
        camYaw = 135
        camPitch = 30
        scene3d = True
    elif 'cam01' in img_name:
        camPosWorld = np.array([400, 225, 265], dtype=np.float32)
        camYaw = -135
        camPitch = 30
        scene3d = True
    elif 'cam02' in img_name:
        camPosWorld = np.array([-490, 170, 265], dtype=np.float32)
        camYaw = -45
        camPitch = 30
        scene3d = True
    elif 'cam03' in img_name:
        camPosWorld = np.array([-490, -275, 265], dtype=np.float32)
        camYaw = 45
        camPitch = 30
        scene3d = True
    elif 'ag2' in img_name:
        camPosWorld = np.array([0, 0, 170], dtype=np.float32)
        camYaw = 0
        camPitch = 15
        scene3d = False
    else:
        # Default camera parameters.
        camPosWorld = np.array([0, 0, 170], dtype=np.float32)
        camYaw = 0
        camPitch = 0
        scene3d = True

    return camPosWorld, camYaw, camPitch, scene3d


def world_to_camera_transl(transl_world, yaw_smpl, img_name):
    """Convert world-space translation to camera-space translation.

    Follows the project2d transformation in the AGORA projection code.

    Args:
        transl_world: World-space translation (x, y, z) in centimeters.
        yaw_smpl: SMPL yaw angle in degrees.
        img_name: Image filename used to select the scene camera parameters.

    Returns:
        Camera-space translation (x, y, z) in meters.
    """
    try:
        import cv2
    except (ImportError, ModuleNotFoundError):
        cv2 = None

    def _rodrigues(rvec):
        """Compute a rotation matrix from an axis-angle vector."""
        theta = np.linalg.norm(rvec)
        if theta < 1e-8:
            return np.eye(3, dtype=np.float32)
        axis = rvec / theta
        x, y, z = axis
        K = np.array([
            [0, -z, y],
            [z, 0, -x],
            [-y, x, 0]
        ], dtype=np.float32)
        I = np.eye(3, dtype=np.float32)
        return I + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)

    # Read the scene camera parameters.
    camPosWorld, camYaw, camPitch, scene3d = get_camera_params_from_filename(img_name)

    # Convert centimeters to meters.
    transl = np.array(transl_world, dtype=np.float32) / 100.0
    camPosWorld = camPosWorld / 100.0

    # Convert Unreal Engine coordinates to OpenCV coordinates.
    transl = unreal2cv2(transl.reshape(1, 3)).reshape(3)
    camPosWorld = unreal2cv2(camPosWorld.reshape(1, 3)).reshape(3)

    # Apply the SMPL yaw rotation.
    # Use yawSMPL - 90 degrees, as in the AGORA projection code.
    yaw_rad = np.radians(yaw_smpl - 90)
    yaw_rvec = np.array([0, yaw_rad, 0], dtype=np.float32)
    if cv2 is not None:
        rotMat_yaw, _ = cv2.Rodrigues(yaw_rvec)
    else:
        rotMat_yaw = _rodrigues(yaw_rvec)
    transl = np.matmul(rotMat_yaw, transl.reshape(3, 1)).reshape(3)

    # Apply the camera rotation.
    # Camera yaw rotation.
    cam_yaw_rad = np.radians(-camYaw)
    cam_yaw_rvec = np.array([0, cam_yaw_rad, 0], dtype=np.float32)
    if cv2 is not None:
        rotMat_cam_yaw, _ = cv2.Rodrigues(cam_yaw_rvec)
    else:
        rotMat_cam_yaw = _rodrigues(cam_yaw_rvec)

    # Camera pitch rotation.
    cam_pitch_rad = np.radians(camPitch)
    cam_pitch_rvec = np.array([cam_pitch_rad, 0, 0], dtype=np.float32)
    if cv2 is not None:
        rotMat_cam_pitch, _ = cv2.Rodrigues(cam_pitch_rvec)
    else:
        rotMat_cam_pitch = _rodrigues(cam_pitch_rvec)

    # Subtract the camera position before applying rotation.
    transl = transl - camPosWorld
    transl = np.matmul(rotMat_cam_yaw, transl.reshape(3, 1)).reshape(3)
    transl = np.matmul(rotMat_cam_pitch, transl.reshape(3, 1)).reshape(3)

    return transl


class AGORA(Dataset):
    CACHE_VERSION = 3
    VAL_CACHE_VERSION = 4

    def __init__(self,
                 split='train',
                 training=False,
                 img_size=896,
                 root_dir=AGORA_DIR,
                 force_build_dataset=0,
                 subsample=1,
                 n_iter=None,
                 crops=[0],
                 flip=1,
                 multi_entry_detection=0,
                 n=-1,
                 *args, **kwargs
                 ):
        super().__init__()

        self.name = 'agora'
        self.annotations_dir = ANNOT_DIR
        self.training = training
        self.img_size = img_size
        self.subsample = subsample
        self.n_iter = n_iter
        self.crops = crops
        self.flip = flip
        self.multi_entry_detection = bool(multi_entry_detection)

        assert split in ['train', 'val', 'test']

        self.root_dir = root_dir
        self.split = split
        self.smplx_dir = os.path.join(self.root_dir, 'others', 'SMPLX')
        cache_version = self.VAL_CACHE_VERSION if split == 'val' else self.CACHE_VERSION
        self.annot_file = os.path.join(
            self.annotations_dir,
            f"{self.name}_{split}_v{cache_version}.pkl",
        )
        self.force_build_dataset = force_build_dataset

        self.annots = None
        if self.force_build_dataset or not os.path.isfile(self.annot_file):
            self.annots = self.build_dataset()
        if self.annots is None:
            with open(self.annot_file, 'rb') as f:
                self.annots = pickle.load(f)

        self.imagenames = list(self.annots.keys())
        self.imagenames.sort()

        if n >= 0:
            self.imagenames = self.imagenames[:n]

        if self.subsample > 1:
            self.imagenames = [self.imagenames[k] for k in np.arange(0, len(self.imagenames), self.subsample).tolist()]

    def __len__(self):
        if self.training:
            return self.n_iter
        else:
            return len(self.imagenames)

    def __repr__(self):
        return f"{self.name}: split={self.split} - N={len(self.imagenames)}"

    @staticmethod
    def _value_at(values, idx, default=None):
        """Read an annotation value from a sequence or scalar."""
        if isinstance(values, (list, tuple)):
            return values[idx] if idx < len(values) else default
        if isinstance(values, np.ndarray):
            if values.ndim == 0:
                return values.item() if idx == 0 else default
            return values[idx] if idx < len(values) else default
        return values if idx == 0 and values is not None else default

    @staticmethod
    def _as_float32_array(value, shape):
        if value is None:
            return np.zeros(shape, dtype=np.float32)
        try:
            arr = np.array(value, dtype=np.float32)
        except Exception:
            arr = np.zeros(shape, dtype=np.float32)
        if arr.shape != shape:
            if arr.size == int(np.prod(shape)):
                arr = arr.reshape(shape)
            else:
                arr = np.zeros(shape, dtype=np.float32)
        return arr

    @staticmethod
    def _as_scalar_float32_array(value, default):
        if value is None:
            value = default
        try:
            return np.asarray([float(value)], dtype=np.float32)
        except Exception:
            return np.asarray([float(default)], dtype=np.float32)

    @staticmethod
    def _camera_space_root_from_joints(joints):
        joints = np.asarray(joints, dtype=np.float32)
        if joints.ndim == 2 and joints.shape[0] > 0 and joints.shape[1] >= 3:
            root = joints[0, :3].astype(np.float32)
            if np.isfinite(root).all():
                return root
        return None

    @classmethod
    def _person_depth(cls, human):
        root = cls._camera_space_root_from_joints(human.get('joints', None))
        if root is not None and root[2] > 0.01:
            return float(root[2])

        transl = np.asarray(human.get('smplx_transl', []), dtype=np.float32).reshape(-1)
        if transl.shape[0] >= 3 and np.isfinite(transl[2]):
            return float(transl[2])

        return -1.0

    def _default_person(self, gender, vertices, joints, joints_2d):
        return {
            'smplx_root_pose': np.zeros((1, 3), dtype=np.float32),
            'smplx_body_pose': np.zeros((21, 3), dtype=np.float32),
            'smplx_jaw_pose': np.zeros((1, 3), dtype=np.float32),
            'smplx_leye_pose': np.zeros((1, 3), dtype=np.float32),
            'smplx_reye_pose': np.zeros((1, 3), dtype=np.float32),
            'smplx_left_hand_pose': np.zeros((15, 3), dtype=np.float32),
            'smplx_right_hand_pose': np.zeros((15, 3), dtype=np.float32),
            'smplx_shape': np.zeros(11, dtype=np.float32),
            'smplx_transl': np.array([0, 0, 5], dtype=np.float32),
            'smplx_gender': str(gender).lower() if gender else 'neutral',
            'verts': vertices,
            'joints': joints,
            'joints_2d': joints_2d,
            'occlusion': np.asarray([0.0], dtype=np.float32),
            'is_valid': np.asarray([1.0], dtype=np.float32),
            'kid': np.asarray([0.0], dtype=np.float32),
        }

    def _build_person_entry(self, row, person_idx, vertices, joints, joints_2d):
        gender = self._value_at(row.get('gender', []), person_idx, 'neutral')
        smplx_rel_path = self._value_at(row.get('gt_path_smplx', []), person_idx, None)
        if not isinstance(smplx_rel_path, str) or len(smplx_rel_path) == 0:
            return self._default_person(gender, vertices, joints, joints_2d)

        smplx_full_path = os.path.join(self.root_dir, 'others', smplx_rel_path.replace('.obj', '.pkl'))
        if not os.path.exists(smplx_full_path):
            return self._default_person(gender, vertices, joints, joints_2d)

        try:
            with open(smplx_full_path, 'rb') as f_smplx:
                smplx_data = pickle.load(f_smplx, encoding='latin1')

            betas_raw = np.asarray(smplx_data.get('betas', np.zeros((1, 10), dtype=np.float32)), dtype=np.float32)
            if betas_raw.ndim == 1:
                betas_raw = betas_raw.reshape(1, -1)
            if betas_raw.ndim >= 2 and betas_raw.shape[-1] == 10:
                betas = np.concatenate([betas_raw[:, :10], np.zeros((betas_raw.shape[0], 1), dtype=np.float32)], axis=-1)
            elif betas_raw.ndim >= 2 and betas_raw.shape[-1] >= 11:
                betas = betas_raw[..., :11].reshape(-1, 11)
            else:
                betas = np.zeros((1, 11), dtype=np.float32)

            global_orient = self._as_float32_array(smplx_data.get('global_orient', np.zeros((1, 3), dtype=np.float32)), (1, 3))
            body_pose = self._as_float32_array(smplx_data.get('body_pose', np.zeros((1, 63), dtype=np.float32)), (1, 63))
            left_hand_pose = self._as_float32_array(smplx_data.get('left_hand_pose', np.zeros((1, 45), dtype=np.float32)), (1, 45))
            right_hand_pose = self._as_float32_array(smplx_data.get('right_hand_pose', np.zeros((1, 45), dtype=np.float32)), (1, 45))
            jaw_pose = self._as_float32_array(smplx_data.get('jaw_pose', np.zeros((1, 3), dtype=np.float32)), (1, 3))
            leye_pose = self._as_float32_array(smplx_data.get('leye_pose', np.zeros((1, 3), dtype=np.float32)), (1, 3))
            reye_pose = self._as_float32_array(smplx_data.get('reye_pose', np.zeros((1, 3), dtype=np.float32)), (1, 3))

            # AGORA already provides joints in camera coordinates.
            # Use the camera-space root joint for translation.

            transl_cam = self._camera_space_root_from_joints(joints)
            if transl_cam is None:
                x = self._value_at(row.get('X', []), person_idx, None)
                y = self._value_at(row.get('Y', []), person_idx, None)
                z = self._value_at(row.get('Z', []), person_idx, None)
                yaw_smpl = self._value_at(row.get('Yaw', []), person_idx, 0)
                if x is not None and y is not None and z is not None:
                    transl_world = np.array([x, y, z], dtype=np.float32)
                else:
                    transl_world = np.asarray(
                        smplx_data.get('transl', np.zeros((1, 3), dtype=np.float32)),
                        dtype=np.float32,
                    ).reshape(1, 3)[0]
                    yaw_smpl = 0

                transl_cam = world_to_camera_transl(transl_world, float(yaw_smpl), row['imgPath'])

            person = {
                'smplx_root_pose': global_orient.reshape(1, 3).astype(np.float32),
                'smplx_body_pose': body_pose.reshape(21, 3).astype(np.float32),
                'smplx_jaw_pose': jaw_pose.reshape(1, 3).astype(np.float32),
                'smplx_leye_pose': leye_pose.reshape(1, 3).astype(np.float32),
                'smplx_reye_pose': reye_pose.reshape(1, 3).astype(np.float32),
                'smplx_left_hand_pose': left_hand_pose.reshape(15, 3).astype(np.float32),
                'smplx_right_hand_pose': right_hand_pose.reshape(15, 3).astype(np.float32),
                'smplx_shape': betas.reshape(-1)[:11].astype(np.float32),
                'smplx_transl': transl_cam.astype(np.float32),
                'smplx_gender': str(gender).lower() if gender else 'neutral',
                'verts': vertices,
                'joints': joints,
                'joints_2d': joints_2d,
                'occlusion': self._as_scalar_float32_array(
                    self._value_at(row.get('occlusion', []), person_idx, 0.0),
                    default=0.0,
                ),
                'is_valid': self._as_scalar_float32_array(
                    self._value_at(row.get('isValid', []), person_idx, True),
                    default=1.0,
                ),
                'kid': self._as_scalar_float32_array(
                    self._value_at(row.get('kid', []), person_idx, False),
                    default=0.0,
                ),
            }
            return person
        except Exception:
            return self._default_person(gender, vertices, joints, joints_2d)

    def _count_people_in_row(self, row):
        keys = ['gt_path_smplx', 'gt_verts', 'gt_joints_3d', 'gt_joints_2d', 'gender', 'X', 'Y', 'Z', 'Yaw', 'occlusion', 'isValid', 'kid']
        n_humans = 0
        for key in keys:
            values = row.get(key, None)
            if isinstance(values, (list, tuple, np.ndarray)):
                try:
                    n_humans = max(n_humans, len(values))
                except TypeError:
                    pass
            elif values is not None:
                n_humans = max(n_humans, 1)
        return max(1, n_humans) if self.split == 'train' else n_humans

    @torch.no_grad()
    def build_dataset(self):
        print(f"Building annotation file for: {self.name} - {self.split}")

        imagename2annot = {}

        if self.split == 'train':
            smplx_files = [f for f in os.listdir(self.smplx_dir) if f.startswith('train_') and f.endswith('.pkl')]
            smplx_files.sort()

            for smplx_file in tqdm(smplx_files):
                train_idx = smplx_file.split('_')[1]
                img_subdir = os.path.join(self.root_dir, f'train_{train_idx}')

                smplx_path = os.path.join(self.smplx_dir, smplx_file)
                with open(smplx_path, 'rb') as f:
                    df = pickle.load(f, encoding='latin1')

                # DataFrame: each row is a person with imgPath, gt_verts, gt_joints_3d, etc.
                for idx in range(len(df)):
                    row = df.iloc[idx]
                    img_name = row['imgPath']

                    # Add _1280x720 suffix to match actual image filenames
                    # e.g., ag_trainset_renderpeople_body_hdri_50mm_5_10_00013.png
                    # -> ag_trainset_renderpeople_body_hdri_50mm_5_10_00013_1280x720.png
                    if not img_name.endswith('_1280x720.png'):
                        img_name = img_name.replace('.png', '_1280x720.png')

                    img_path = os.path.join(img_subdir, img_name)

                    if not os.path.exists(img_path):
                        continue

                    try:
                        width, height = Image.open(img_path).size
                    except:
                        continue

                    # Build all humans in this image (each AGORA row stores a per-image list of humans)
                    verts_list = row['gt_verts']
                    joints_list = row['gt_joints_3d']
                    joints_2d_list = row['gt_joints_2d']

                    # Compute focal length with the AGORA projection formula.
                    # Parse the scene from img_name without the _1280x720 suffix.
                    focal = get_focal_from_filename(row['imgPath'], width, height)
                    princpt = np.array([width / 2, height / 2], dtype=np.float32)

                    if img_path not in imagename2annot:
                        imagename2annot[img_path] = {
                            'focal': focal,
                            'princpt': princpt,
                            'size': np.array([width, height], dtype=np.int32),
                            'humans': []
                        }

                    n_humans = self._count_people_in_row(row)
                    for person_idx in range(n_humans):
                        vertices = self._as_float32_array(self._value_at(verts_list, person_idx, None), (10475, 3))
                        joints = self._as_float32_array(self._value_at(joints_list, person_idx, None), (127, 3))
                        joints_2d = self._as_float32_array(self._value_at(joints_2d_list, person_idx, None), (127, 2))
                        # Scale from 4K (3840x2160) to 720p (1280x720)
                        joints_2d = joints_2d * (720.0 / 2160.0)

                        person = self._build_person_entry(row, person_idx, vertices, joints, joints_2d)
                        imagename2annot[img_path]['humans'].append(person)

        elif self.split == 'val':
            val_smplx_dir = os.path.join(self.root_dir, 'others', 'validation_SMPLX', 'SMPLX')
            smplx_files = [f for f in os.listdir(val_smplx_dir) if f.startswith('validation_') and f.endswith('.pkl')]
            smplx_files.sort()

            for smplx_file in tqdm(smplx_files):
                val_idx = smplx_file.split('_')[1]
                img_subdir = os.path.join(self.root_dir, 'validation')

                smplx_path = os.path.join(val_smplx_dir, smplx_file)
                with open(smplx_path, 'rb') as f:
                    df = pickle.load(f, encoding='latin1')

                for idx in range(len(df)):
                    row = df.iloc[idx]
                    img_name = row['imgPath']

                    if not img_name.endswith('_1280x720.png'):
                        img_name = img_name.replace('.png', '_1280x720.png')

                    img_path = os.path.join(img_subdir, img_name)

                    if not os.path.exists(img_path):
                        continue

                    try:
                        width, height = Image.open(img_path).size
                    except:
                        continue

                    verts_list = row['gt_verts']
                    joints_list = row['gt_joints_3d']
                    joints_2d_list = row['gt_joints_2d']

                    # Compute focal length with the AGORA projection formula.
                    focal = get_focal_from_filename(row['imgPath'], width, height)
                    princpt = np.array([width / 2, height / 2], dtype=np.float32)

                    if img_path not in imagename2annot:
                        imagename2annot[img_path] = {
                            'focal': focal,
                            'princpt': princpt,
                            'size': np.array([width, height], dtype=np.int32),
                            'humans': []
                        }

                    n_humans = self._count_people_in_row(row)
                    for person_idx in range(n_humans):
                        vertices = self._as_float32_array(self._value_at(verts_list, person_idx, None), (10475, 3))
                        joints = self._as_float32_array(self._value_at(joints_list, person_idx, None), (127, 3))
                        joints_2d = self._as_float32_array(self._value_at(joints_2d_list, person_idx, None), (127, 2))
                        joints_2d = joints_2d * (720.0 / 2160.0)

                        person = self._build_person_entry(row, person_idx, vertices, joints, joints_2d)
                        imagename2annot[img_path]['humans'].append(person)

        elif self.split == 'test':
            test_img_dir = os.path.join(self.root_dir, 'test')
            test_images = [f for f in os.listdir(test_img_dir) if f.endswith('.png')]

            for img_name in tqdm(test_images):
                img_path = os.path.join(test_img_dir, img_name)
                try:
                    width, height = Image.open(img_path).size
                except:
                    continue

                # Compute focal length with the AGORA projection formula.
                focal = get_focal_from_filename(img_name, width, height)
                princpt = np.array([width / 2, height / 2], dtype=np.float32)

                imagename2annot[img_path] = {
                    'focal': focal,
                    'princpt': princpt,
                    'size': np.array([width, height], dtype=np.int32),
                    'humans': []
                }

        cache_dir = os.path.dirname(self.annot_file)
        os.makedirs(cache_dir, exist_ok=True)
        print(f"Saving into {self.annot_file}")
        temporary = tempfile.NamedTemporaryFile(dir=cache_dir, suffix='.tmp', delete=False)
        try:
            with temporary:
                pickle.dump(imagename2annot, temporary, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(temporary.name, self.annot_file)
        finally:
            if os.path.exists(temporary.name):
                os.unlink(temporary.name)

        return imagename2annot

    def __getitem__(self, idx):
        if self.training:
            idx = random.choices(range(len(self.imagenames)))[0]
        else:
            pass

        imagename = self.imagenames[idx]
        annot = self.annots[imagename].copy()
        annot['imagename'] = imagename

        img_path = os.path.join(self.root_dir, imagename) if not imagename.startswith(self.root_dir) else imagename

        img_pil = Image.open(img_path)
        if img_pil.mode != 'RGB':
            img_pil = img_pil.convert('RGB')

        real_width, real_height = annot['size']

        K = np.eye(3)
        princpt = annot['princpt'].copy()
        princpt_width, princpt_height = princpt[0] / real_width, princpt[1] / real_height
        K[[0, 1], [-1, -1]] = self.img_size * np.asarray([princpt_width, princpt_height])
        focal = annot['focal'].copy()
        K[[0, 1], [0, 1]] = focal / (max([real_width, real_height]) / self.img_size)

        flip = self.flip and random.choice([0, 1]) and self.training
        if flip:
            img_pil = ImageOps.mirror(img_pil)
            K[0, -1] = self.img_size - K[0, -1]


        crop = random.choice(self.crops) if self.training else 0
        if crop == 0:
            img_pil = ImageOps.contain(img_pil, (self.img_size, self.img_size))
            img_pil = ImageOps.pad(img_pil, size=(self.img_size, self.img_size))
        else:
            raise NameError(f"Unknown crop type: {crop}")

        img_array = np.asarray(img_pil)
        img_array = normalize_rgb(img_array, imagenet_normalization=1)

        annot['K'] = K
        annot.pop('princpt', None)
        annot.pop('focal', None)

        _humans = annot['humans'].copy()
        annot.pop('humans')

        if self.training:
            humans = [hum for hum in _humans if self._person_depth(hum) > 0.01]
        else:
            humans = [hum for hum in _humans]

        if self.training and not humans:
            humans = [{
                'smplx_root_pose': np.zeros((1, 3), dtype=np.float32),
                'smplx_body_pose': np.zeros((21, 3), dtype=np.float32),
                'smplx_jaw_pose': np.zeros((1, 3), dtype=np.float32),
                'smplx_leye_pose': np.zeros((1, 3), dtype=np.float32),
                'smplx_reye_pose': np.zeros((1, 3), dtype=np.float32),
                'smplx_left_hand_pose': np.zeros((15, 3), dtype=np.float32),
                'smplx_right_hand_pose': np.zeros((15, 3), dtype=np.float32),
                'smplx_shape': np.zeros(11, dtype=np.float32),
                'smplx_transl': np.array([0, 0, 5], dtype=np.float32),
                'smplx_gender': 'neutral',
                'verts': np.zeros((10475, 3), dtype=np.float32),
                'joints': np.zeros((127, 3), dtype=np.float32),
                'joints_2d': np.zeros((127, 2), dtype=np.float32),
                'occlusion': np.asarray([0.0], dtype=np.float32),
                'is_valid': np.asarray([1.0], dtype=np.float32),
                'kid': np.asarray([0.0], dtype=np.float32),
            }]

        l_dist = [self._person_depth(hum) for hum in humans]
        indexed_lst = list(enumerate(l_dist))
        sorted_indexed = sorted(indexed_lst, key=lambda x: x[1], reverse=False)
        sorted_indices = [index for index, value in sorted_indexed]
        annot['humans'] = [humans[h_idx] for h_idx in sorted_indices]

        for hum in annot['humans']:
            hum.setdefault('occlusion', np.asarray([0.0], dtype=np.float32))
            hum.setdefault('is_valid', np.asarray([1.0], dtype=np.float32))
            hum.setdefault('kid', np.asarray([0.0], dtype=np.float32))
            hum['smplx_gender_id'] = np.asarray({'neutral': 0, 'male': 1, 'female': 2}.get(hum['smplx_gender'], 0))

        if flip:
            humans = []
            for hum in annot['humans']:
                _hum = hum.copy()

                _hum['smplx_transl'] = hum['smplx_transl'].copy()
                _hum['smplx_transl'][0] = -hum['smplx_transl'][0]

                _pose = hum['smplx_root_pose'].copy()
                _pose[:, 1:3] *= -1
                _hum['smplx_root_pose'] = _pose

                _pose = hum['smplx_jaw_pose'].copy()
                _pose[:, 1:3] *= -1
                _hum['smplx_jaw_pose'] = _pose

                _pose = hum['smplx_body_pose'].copy()
                orig_flip_pairs = ((0, 1), (3, 4), (6, 7), (9, 10), (12, 13), (15, 16), (17, 18), (19, 20))
                for pair in orig_flip_pairs:
                    _pose[pair[0], :], _pose[pair[1], :] = _pose[pair[1], :].copy(), _pose[pair[0], :].copy()
                _pose[:, 1:3] *= -1
                _hum['smplx_body_pose'] = _pose

                lhand, rhand = hum['smplx_left_hand_pose'].copy(), hum['smplx_right_hand_pose'].copy()
                lhand[:, 1:3] *= -1
                rhand[:, 1:3] *= -1
                _hum['smplx_right_hand_pose'], _hum['smplx_left_hand_pose'] = lhand, rhand

                if 'smplx_leye_pose' in hum and 'smplx_reye_pose' in hum:
                    leye, reye = hum['smplx_leye_pose'].copy(), hum['smplx_reye_pose'].copy()
                    leye[:, 1:3] *= -1
                    reye[:, 1:3] *= -1
                    _hum['smplx_reye_pose'], _hum['smplx_leye_pose'] = leye, reye

                humans.append(_hum)

            annot.pop('humans')
            annot['humans'] = humans

        return img_array, annot

    def evaluate(self, outs, cur_sample_idx):
        raise NotImplementedError("AGORA evaluation not implemented yet")


def collate_fn(x, *args, **kwargs):
    y = {}

    bs = len(x)

    img_array = torch.from_numpy(np.stack([x[i][0] for i in range(bs)])).float()
    y['imagename'] = np.stack([x[i][1]['imagename'] for i in range(bs)])

    y['K'] = torch.from_numpy(np.stack([x[i][1]['K'] for i in range(bs)])).float()

    y['n_humans'] = torch.from_numpy(np.stack([len(x[i][1]['humans']) for i in range(bs)])).float()
    max_persons = int(max(y['n_humans']))

    l_valid_humans = []
    for i in range(bs):
        n_humans = len(x[i][1]['humans'])
        valid_humans = np.concatenate([np.ones(n_humans), np.zeros(max_persons - n_humans)])
        l_valid_humans.append(valid_humans)
    y['valid_humans'] = torch.from_numpy(np.stack(l_valid_humans)).float()

    all_keys = []
    key2shape = {}
    for i in range(bs):
        for h in range(len(x[i][1]['humans'])):
            keys = list(x[i][1]['humans'][h].keys())
            for k in keys:
                if isinstance(x[i][1]['humans'][h][k], np.ndarray):
                    all_keys.append(k)
                    key2shape[k] = x[i][1]['humans'][h][k].shape

    unique_keys = list(set(all_keys))

    for key in unique_keys:
        shape = key2shape[key]
        if len(shape) == 1:
            dtype = torch.float32
            fill_value = 0.0
        elif len(shape) == 2:
            dtype = torch.float32
            fill_value = 0.0
        else:
            dtype = torch.float32
            fill_value = 0.0

        tensor = np.zeros((bs, max_persons, *shape), dtype=np.float32)
        for i in range(bs):
            n_humans = len(x[i][1]['humans'])
            for h in range(n_humans):
                if key in x[i][1]['humans'][h]:
                    tensor[i, h] = x[i][1]['humans'][h][key]

        y[key] = torch.from_numpy(tensor).float()

    return img_array, y


if __name__ == '__main__':
    dataset = AGORA(split='train', force_build_dataset=1, training=True, img_size=896)
    print(dataset)

    img_array, annot = dataset.__getitem__(0)
    print(f"Image shape: {img_array.shape}")
    print(f"Number of humans: {len(annot['humans'])}")
    print(f"Keys in annot: {list(annot.keys())}")
