# Multi-HMR
# Copyright (c) 2024-present NAVER Corp.
# CC BY-NC-SA 4.0 license
"""External asset locations. Run entrypoints from the repository root."""
import os

SMPLX_DIR = os.environ.get('SMPLX_DIR', 'checkpoints/smplx/models')
SMPL_DIR = os.environ.get('SMPL_DIR', 'checkpoints/smpl/models')
MEAN_PARAMS = os.environ.get('MEAN_PARAMS', 'checkpoints/smpl_mean_params.npz')
CACHE_DIR_MULTIHMR = 'checkpoints'
SMPLX2SMPL_REGRESSOR = os.environ.get('SMPLX2SMPL_REGRESSOR', 'checkpoints/smplx/smplx2smpl.pkl')
ANNOT_DIR = os.environ.get('ANNOT_DIR', 'data')
BEDLAM_DIR = os.environ.get('BEDLAM_DIR', 'data/BEDLAM')
AGORA_DIR = os.environ.get('AGORA_DIR', 'data/AGORA')
CUFFS_DIR = os.environ.get('CUFFS_DIR', 'data/CUFFS')
EHF_DIR = os.environ.get('EHF_DIR', 'data/EHF/EHF')
THREEDPW_DIR = os.environ.get('THREEDPW_DIR', 'data/3DPW')
