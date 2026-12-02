# MACRO

**Occlusion-Robust Single-Shot Whole-Body Mesh Recovery via Multi-Anchor Context Refinement**

![ACCV 2026](https://img.shields.io/badge/ACCV-2026-2563eb) [![License: Non-Commercial](https://img.shields.io/badge/License-Non--Commercial-64748b)](LICENSE.txt)

**English** · [简体中文](README_zh-CN.md)

MACRO (**Multi-Anchor Context Refinement for Occlusion**) is a single-shot framework for multi-person whole-body mesh recovery under occlusion. From a full RGB image, it jointly predicts a variable-size set of SMPL-X humans, including pose, shape, facial expression, and 3D translation.

Occlusion and truncation obscure person-entry cues, while fine hand articulation depends on local image evidence. MACRO organizes person discovery and refinement around complementary anatomical anchors: head and pelvis entries initialize human queries, gated bidirectional state-space mixing propagates context between visible regions, and predicted wrists anchor local hand refinement. The pipeline shares dense image features and retains single-shot inference.

This repository provides the model implementation, staged training and evaluation code, configurations for 672/896 input resolutions, and a single-image demo.

## 🧩 Method

The DINOv2 encoder and iterative Human Perception Head (HPH) follow a design compatible with [Multi-HMR](https://github.com/naver/multi-hmr). MACRO reformulates human-query formation, local hand refinement, and context modeling through three modules.

Pipeline: **Dense image encoding → Multi-entry human querying → Gated context refinement → Coarse HPH reconstruction → Wrist-centered refinement → Cross-entry deduplication**.

### Multi-Entry Human Querying

Separate confidence scores and 2D offsets are predicted for head and pelvis entries on the dense feature map. Each valid entry creates a human query that combines image features, camera-ray positional encoding, and a learned entry-type embedding, with the person-center convention matched to that entry. The complementary anchors allow either visible landmark to initialize a person. After mesh reconstruction, cross-entry hypotheses are reconciled using the predicted pelvis projections to produce a final mesh for each person.

### Wrist-Centered HandAttn

Projected left and right wrists from the coarse SMPL-X reconstruction anchor **5×5 local token windows** on the shared feature map. Both hands use a shared single-layer lightweight Transformer decoder, with a side embedding distinguishing left from right and one query per hand retrieving evidence from its window. The human query and bilateral hand descriptors jointly predict hand-rotation residuals and a quality gate shared by both hands. Residual updates apply only to **30 hand-joint rotations**, preserving the coarse body pose, shape, and expression.

### Entry-Aware Context Mamba

A single bidirectional Mamba layer models image context before HPH cross-attention and fuses the forward and backward scan outputs. Image context, valid human queries, and the normalized head/pelvis entry distribution condition a scalar gate for each image, controlling the strength of the residual context update. The refined context supports subsequent human decoding, and the module is jointly optimized through the human reconstruction objectives.

## 📊 Results

MACRO ranks among the top three on **15 of 16 metrics** in the paper's unified evaluation. Selected results against the released Multi-HMR-896 checkpoint are shown below; the detection threshold is 0.5. Errors are in millimeters and F1 is in percent.

| Metric | Multi-HMR-896 | MACRO-896 |
| :--- | ---: | ---: |
| 3DPW PVE ↓ | 87.9 | **82.3** |
| 3DPW MPJPE ↓ | 73.0 | **69.6** |
| 3DPW PA-MPJPE ↓ | 45.0 | **43.7** |
| AGORA NMVE ↓ | 79.4 | **71.7** |
| AGORA F1 ↑ | 89.2 | **92.6** |
| BEDLAM PA-PVE ↓ | 34.6 | **34.1** |

On AGORA, recall improves by **8.04 / 9.91 percentage points** in the **50–70% / 70–90% occlusion** groups. Full comparisons and ablations are reported in the paper. The compared models use their respective training protocols.

## 🛠️ Setup

Use Linux with an NVIDIA GPU, NVIDIA driver, CUDA Toolkit 11.8 (`nvcc`), and GCC/G++. Run commands from the repository root and set `CUDA_HOME` to your toolkit directory.

| Component | Version |
| :--- | :--- |
| Python | 3.9 |
| PyTorch | 2.0.1+cu118 |
| CUDA Toolkit / PyTorch CUDA runtime | 11.8 |
| NumPy / SciPy | 1.23.5 / 1.10.1 |
| mamba-ssm / causal-conv1d | 1.1.3.post1 / 1.1.1 |
| Triton / Transformers | 2.0.0 / 4.35.2 |

Install PyTorch, base dependencies, causal-conv1d, and the remaining Mamba dependencies in order:

```bash
conda create -n macro python=3.9 -y
conda activate macro

export CUDA_HOME=/usr/local/cuda-11.8
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
nvcc --version

python -m pip install "pip<25" "setuptools<70" wheel packaging ninja
python -m pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt --no-build-isolation
python -m pip install causal-conv1d==1.1.1 -c requirements-mamba.txt --no-build-isolation
python -m pip install -r requirements-mamba.txt --no-build-isolation

git clone https://github.com/facebookresearch/dinov2.git vendor/dinov2_repo
git -C vendor/dinov2_repo checkout --detach 2302b6bf46953431b969155307b9bed152754069

export DINOV2_REPO="$PWD/vendor/dinov2_repo"
export PYTHONPATH="$PWD"
export PYOPENGL_PLATFORM=egl
export XFORMERS_DISABLED=1
python -m pip check
python scripts/check_environment.py
```

Set these environment variables in each new shell. This setup uses EGL rendering and PyTorch attention. The environment check validates dependency versions and imports, then runs Mamba CUDA forward/backward.

## 📁 Assets and data

Obtain model assets and datasets from their providers: [SMPL-X](https://smpl-x.is.tue.mpg.de/), [SMPL](https://smpl.is.tue.mpg.de/), [BEDLAM](https://bedlam.is.tue.mpg.de/), [AGORA](https://agora.is.tue.mpg.de/), [CUFFS](https://download.europe.naverlabs.com/ComputerVision/MultiHMR/CUFFS/), and [3DPW](https://virtualhumans.mpi-inf.mpg.de/3DPW/). EHF is distributed through SMPL-X. Place DINOv2 weights, mean parameters, regressors, and vertex subsets as follows:

```text
checkpoints/
  dinov2_vitl14_pretrain.pth
  smpl_mean_params.npz
  smplx/
    models/smplx/SMPLX_NEUTRAL.npz
    smplx2smpl.pkl
    body_verts_smplx.npy
    SMPL-X__FLAME_vertex_ids.npy
    MANO_SMPLX_vertex_ids.pkl
  smpl/
    models/smpl/SMPL_MALE.pkl
    models/smpl/SMPL_FEMALE.pkl
    J_regressor_h36m.npy
```

Paths are configurable through environment variables in [utils/constants.py](utils/constants.py):

```bash
export SMPLX_DIR="$PWD/checkpoints/smplx/models"
export SMPL_DIR="$PWD/checkpoints/smpl/models"
export MEAN_PARAMS="$PWD/checkpoints/smpl_mean_params.npz"
export SMPLX2SMPL_REGRESSOR="$PWD/checkpoints/smplx/smplx2smpl.pkl"
export BEDLAM_DIR=/path/to/BEDLAM
export AGORA_DIR=/path/to/AGORA
export CUFFS_DIR=/path/to/CUFFS
export EHF_DIR=/path/to/EHF/EHF
export THREEDPW_DIR=/path/to/3DPW
export ANNOT_DIR="$PWD/data"
```

Keep the providers' directory structures. BEDLAM, AGORA, EHF, and 3DPW annotation caches are built on first load. Stages 1–3 train on BEDLAM + AGORA; stages 4–5 add CUFFS. Evaluation uses BEDLAM + AGORA + EHF + 3DPW; keep dataset, split, and sampling lists aligned when editing them.

## 🚀 Usage

### Staged training

Run the five stages in order. B, A, and C denote BEDLAM, AGORA, and CUFFS.

| Configuration | Modules | Data | Batch/GPU | Peak LR | Iterations |
| :--- | :--- | :--- | ---: | ---: | ---: |
| [stage1_multientry_672.yaml](configs/stage1_multientry_672.yaml) | Multi-Entry | B+A | 12 | 5e-5 | 65000 |
| [stage2_handattn_672.yaml](configs/stage2_handattn_672.yaml) | Multi-Entry + HandAttn | B+A | 8 | 1e-5 | 30000 |
| [stage3_handattn_896.yaml](configs/stage3_handattn_896.yaml) | Multi-Entry + HandAttn | B+A | 4 | 3e-6 | 30000 |
| [stage4_cuffs_896.yaml](configs/stage4_cuffs_896.yaml) | Multi-Entry + HandAttn | B+A+C | 4 | 2e-6 | 8000 |
| [stage5_macro_896.yaml](configs/stage5_macro_896.yaml) | Full MACRO | B+A+C | 4 | 1e-6 | 6000 |

```bash
for config in \
  configs/stage1_multientry_672.yaml \
  configs/stage2_handattn_672.yaml \
  configs/stage3_handattn_896.yaml \
  configs/stage4_cuffs_896.yaml \
  configs/stage5_macro_896.yaml
do
  torchrun --standalone --nproc_per_node=4 scripts/train.py --config "$config"
done
```

Batch size is per GPU. With four GPUs, the total batch sizes are **48, 32, 16, 16, and 16**. Learning rates are absolute and are not automatically scaled with GPU count. Each stage uses linear warm-up and cosine decay. The 2D reprojection loss ramps up after the first three epochs, and HandAttn auxiliary losses are introduced gradually.

Stage 1 starts from DINOv2 backbone weights. Each later stage loads the preceding stage's best checkpoint from `outputs/<stage>/checkpoints/<stage>_best.pt` and starts a fresh optimizer and scheduler. All active trainable modules are optimized together.

| Option | Behavior |
| :--- | :--- |
| `--pretrained /path/to/model.pt` | Override the stage's initialization checkpoint. |
| `--resume /path/to/training_checkpoint.pt` | Restore the model, optimizer, scheduler, scaler, and progress; takes precedence over stage initialization. |

Use the matching stage configuration for evaluation, export, and the demo. Full MACRO uses `configs/stage5_macro_896.yaml`.

### Inference weights

Export a training checkpoint using its matching model configuration:

```bash
python scripts/export_weights.py --checkpoint /path/to/training_checkpoint.pt \
  --config configs/stage5_macro_896.yaml --output checkpoints/macro_896.pt
```

The inference package contains core model tensors and model configuration; SMPL-X tensors are loaded from external assets. Evaluation and the demo accept this format. Use a full training checkpoint with `--resume`.

### Evaluation

Use matching weights and configuration; the paper model uses 896 resolution.

```bash
python scripts/train.py --config configs/stage5_macro_896.yaml \
  --eval_only 1 --pretrained /path/to/macro.pt --pretrained_backbone 0 \
  --val_subsample 1 1 1 1 --val_n -1 -1 -1 -1 \
  --eval_det_thresh 0.5 --nms_kernel_size 3
```

### Single-image demo

```bash
python scripts/demo.py --image /path/to/image.jpg \
  --checkpoint /path/to/macro.pt --config configs/stage5_macro_896.yaml \
  --output outputs/prediction.pt
```

The demo saves per-person predictions as CPU tensors. The default field of view is 60 degrees; adjust it with `--fov`.

## 📖 Citation

```bibtex
@inproceedings{macro2026,
    title={MACRO: Occlusion-Robust Single-Shot Whole-Body Mesh Recovery via Multi-Anchor Context Refinement},
    author={Chen, Yiming and Li, Quanfeng and Liu, Hongbin and Zhang, Nan},
    booktitle={Asian Conference on Computer Vision (ACCV)},
    year={2026}
}
```

## 🙏 Acknowledgements and license

MACRO builds on [Multi-HMR](https://github.com/naver/multi-hmr), [DINOv2](https://github.com/facebookresearch/dinov2), [Mamba](https://github.com/state-spaces/mamba), and SMPL-X. We thank the BEDLAM, AGORA, CUFFS, EHF, and 3DPW dataset providers.

Copyright © 2026 **Yiming Chen (陈一鸣)** for original MACRO contributions and modifications. Non-commercial use is governed by [LICENSE.txt](LICENSE.txt). The unchanged [Multi-HMR license](licenses/Multi-HMR.txt) and third-party notices in [NOTICE.txt](NOTICE.txt) are retained. External datasets and model assets follow their respective terms.
