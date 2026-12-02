#!/usr/bin/env python
# Copyright (c) 2026 Yiming Chen (MACRO contributions).
# See LICENSE.txt and NOTICE.txt for terms and third-party notices.

# MACRO training and evaluation entrypoint.
# Shared training and evaluation pipeline.

import os
import sys
from argparse import ArgumentParser

import yaml

# Add project root to sys.path so we can import datasets, core, utils, etc.
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import scripts.engine as train_base
from core.loss import Loss
from core.macro import MACRO


def load_config(config_path):
    """Load YAML config file and return as flat dict."""
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg if cfg is not None else {}


if __name__ == "__main__":
    # Select the public model.
    train_base.Model = MACRO

    parser = ArgumentParser()

    # Config file support
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")

    parser.add_argument("--train_data", type=str, nargs="+", default="BEDLAM")
    parser.add_argument("--train_split", type=str, nargs="+", default="training")
    parser.add_argument("--train_n", type=int, nargs="+", default=-1)
    parser.add_argument(
        "--body_model",
        type=str,
        default="smplx",
        choices=["smpl", "smplx"],
        help="Body model type for training: smpl for SMPL datasets (3DPW), smplx for SMPL-X datasets (BEDLAM, AGORA, CUFFS)",
    )
    parser.add_argument("--val_data", type=str, nargs="+", default=["BEDLAM", "EHF", "THREEDPW"])
    parser.add_argument("--val_split", type=str, nargs="+", default=["validation", "test", "test"])
    parser.add_argument("--val_n", type=int, nargs="+", default=[-1, -1, -1])
    parser.add_argument("--val_subsample", type=int, nargs="+", default=[25, 1, 20])
    parser.add_argument("--save_dir", type=str, default="logs")
    parser.add_argument("--name", type=str, default="macro")
    parser.add_argument(
        "--pretrained",
        type=str,
        default=None,
        help="Load model weights only (start from epoch 0)",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume training from checkpoint (restores epoch, optimizer, scheduler)",
    )
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=1,
        help="Validation/eval dataloader batch size (independent from train batch size).",
    )
    parser.add_argument("--train_subsample", type=int, nargs="+", default=1)
    parser.add_argument("--train_mix_ratio", type=float, nargs="+", default=1.0)
    parser.add_argument("--train_mix_seed", type=int, default=0)
    parser.add_argument(
        "--seed",
        type=int,
        default=3407,
        help="Global random seed for reproducible training runs.",
    )
    parser.add_argument(
        "--deterministic",
        type=int,
        default=0,
        choices=[0, 1],
        help="Enable deterministic CUDA/cuDNN behavior (slower but more reproducible).",
    )
    parser.add_argument("--num_workers", "-j", type=int, default=8)
    parser.add_argument(
        "--eval_num_workers",
        type=int,
        default=0,
        help="Number of workers for validation/eval dataloaders.",
    )
    parser.add_argument(
        "--dist_timeout_min",
        type=int,
        default=120,
        help="Distributed process-group timeout in minutes",
    )
    parser.add_argument("--img_size", type=int, default=336)
    parser.add_argument(
        "--pretrained_backbone",
        type=int,
        default=1,
        choices=[0, 1],
        help="Load DINOv2 pretrained backbone weights",
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default="dinov2_vits14",
        choices=["dinov2_vitl14", "dinov2_vitb14", "dinov2_vits14"],
    )
    parser.add_argument("--n_iters_per_epoch", "-iter", type=int, default=100)
    parser.add_argument("--log_freq", type=int, default=100)
    parser.add_argument("--max_iter", type=int, default=10000)
    parser.add_argument("--nb_max_ckpt", type=int, default=10)
    parser.add_argument("--save_freq", type=int, default=10, help="Save checkpoint every N epochs")
    parser.add_argument("--eval_freq", type=int, default=50, help="Evaluate every N epochs")
    parser.add_argument(
        "--ddp_find_unused_parameters",
        type=int,
        default=1,
        choices=[0, 1],
        help="DDP find_unused_parameters flag",
    )
    parser.add_argument(
        "--amp",
        type=int,
        default=1,
        choices=[0, 1],
        help="Use Automatic Mixed Precision for pretraining",
    )
    parser.add_argument(
        "--use_efficient_attention",
        type=int,
        default=1,
        choices=[0, 1],
        help="Use Automatic Mixed Precision for pretraining",
    )
    parser.add_argument("--learning_rate", "-lr", type=float, default=5e-6, help="learning rate (absolute lr)")
    parser.add_argument("--warmup_epochs", type=int, default=5, help="Number of warmup epochs")
    parser.add_argument(
        "--grad_clip_norm",
        type=float,
        default=100.0,
        help="If >0, clip global gradient norm to this value before optimizer.step()",
    )
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="cosine",
        choices=["cosine"],
        help="Warm-up followed by cosine learning-rate decay",
    )
    parser.add_argument(
        "--min_learning_rate",
        type=float,
        default=0.0,
        help="Minimum learning rate for cosine decay",
    )
    parser.add_argument("--eval_only", type=int, default=0, choices=[0, 1])
    parser.add_argument(
        "--eval_parts",
        nargs="*",
        choices=["hand", "face"],
        default=None,
        help="Select extra part metrics. By default, EHF requires hand metrics and other part metrics use available assets.",
    )
    parser.add_argument("--person_center", type=str, default="head", choices=["pelvis", "head", "nose"])
    parser.add_argument("--visu_to_save", type=int, default=10)
    parser.add_argument(
        "--save_val_visu",
        type=int,
        default=0,
        choices=[0, 1],
        help="Enable validation mesh rendering during training evaluation",
    )
    parser.add_argument(
        "--monitor_val_loss",
        type=int,
        default=1,
        choices=[0, 1],
        help="Run a lightweight validation-loss pass during evaluation rounds",
    )
    parser.add_argument(
        "--val_loss_dataset",
        type=str,
        default="bedlam",
        help="Dataset name used for validation-loss monitoring (case-insensitive)",
    )
    parser.add_argument(
        "--val_loss_max_batches",
        type=int,
        default=100,
        help="Max batches for validation-loss pass (<=0 means full loader)",
    )
    parser.add_argument("--extension", type=str, default="png", choices=["png", "jpg"])
    parser.add_argument("--res", type=int, default=None, choices=[None, 512, 1280])
    parser.add_argument("--num_betas", type=int, default=10, choices=[10, 11])
    parser.add_argument("--det_thresh", type=float, default=0.2)
    parser.add_argument(
        "--eval_det_thresh",
        type=float,
        default=-1.0,
        help="If >0, use this threshold during validation/eval (keeps train/infer det_thresh unchanged)",
    )
    parser.add_argument("--nms_kernel_size", type=int, default=3)
    parser.add_argument(
        "--multi_entry_detection",
        type=int,
        default=0,
        choices=[0, 1],
        help="Enable head/pelvis multi-entry human querying.",
    )
    parser.add_argument(
        "--part_refine_enable",
        type=int,
        default=0,
        choices=[0, 1],
        help="Enable wrist-centered hand refinement (default off).",
    )
    parser.add_argument(
        "--part_refine_hand",
        type=int,
        default=0,
        choices=[0, 1],
        help="Enable hand residual refinement branch in HandAttn (requires part_refine_enable=1).",
    )
    parser.add_argument(
        "--part_refine_hidden_dim",
        type=int,
        default=1024,
        help="Hidden dimension used by HandAttn refinement MLP heads.",
    )
    parser.add_argument(
        "--part_refine_dropout",
        type=float,
        default=0.0,
        help="Dropout in HandAttn refinement MLP heads.",
    )
    parser.add_argument(
        "--part_refine_residual_scale",
        type=float,
        default=0.05,
        help="Residual scaling factor for hand-pose refinements.",
    )
    parser.add_argument(
        "--part_refine_detach_anchor",
        type=int,
        default=1,
        choices=[0, 1],
        help="Detach coarse anchor coordinates before local feature sampling in HandAttn.",
    )
    parser.add_argument(
        "--agora_selection_metric",
        type=str,
        default="nmve",
        choices=["nmve", "b_pve", "pve"],
        help="Metric used to select best checkpoint on AGORA validation",
    )
    parser.add_argument(
        "--overall_selection_weights",
        type=float,
        nargs="+",
        default=1.0,
        help="Weights aligned with val_data for composite checkpoint selection / early stopping",
    )
    parser.add_argument(
        "--early_stop_patience",
        type=int,
        default=0,
        help="Stop if monitored validation metric does not improve for N eval rounds (0 disables)",
    )
    parser.add_argument(
        "--early_stop_min_delta",
        type=float,
        default=0.0,
        help="Minimum decrease required to count as improvement for early stopping metric",
    )
    parser.add_argument(
        "--early_stop_dataset",
        type=str,
        default="auto",
        help="Validation dataset name to monitor for early stopping (auto prefers AGORA, use overall for composite early stopping)",
    )
    parser.add_argument(
        "--early_stop_metric",
        type=str,
        default="auto",
        choices=["auto", "overall", "nmve", "b_pve", "pve"],
        help="Validation metric for early stopping (auto uses selection metric)",
    )
    parser.add_argument("--crops", type=int, nargs="+", default=[0])
    parser.add_argument("--flip", type=int, default=1, choices=[0, 1])
    parser.add_argument("--brightness", type=float, default=0.0)
    parser.add_argument("--contrast", type=float, default=0.0)
    parser.add_argument("--saturation", type=float, default=0.0)
    parser.add_argument("--hue", type=float, default=0.0)

    parser = Loss.add_specific_args(parser)
    parser = MACRO.add_specific_args(parser)

    # First parse to get config path
    args, _ = parser.parse_known_args()

    # Load YAML config if provided, then re-parse CLI to override
    if args.config is not None:
        cfg = load_config(args.config)
        parser.set_defaults(**cfg)

    # Re-parse: CLI values override YAML defaults
    args = parser.parse_args()
    args.max_epochs = args.max_iter // args.n_iters_per_epoch

    if args.resume:
        args.pretrained = None
    if args.pretrained or args.resume:
        args.pretrained_backbone = 0
    for key in ('pretrained', 'resume'):
        path = getattr(args, key, None)
        if path and not os.path.isfile(path):
            parser.error(f"--{key} does not exist: {path}")
    if args.eval_only and not (args.pretrained or args.resume):
        parser.error("Evaluation requires --pretrained or --resume; no weights are bundled.")
    train_base.main(args)
