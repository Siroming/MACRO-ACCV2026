# MACRO

**基于多锚点上下文细化的抗遮挡单阶段全身人体网格重建**

![ACCV 2026](https://img.shields.io/badge/ACCV-2026-2563eb) [![License: Non-Commercial](https://img.shields.io/badge/License-Non--Commercial-64748b)](LICENSE.txt)

[English](README.md) · **简体中文**

MACRO（**Multi-Anchor Context Refinement for Occlusion**）是一个面向遮挡场景的单阶段多人全身人体网格重建框架。从完整的 RGB 图像出发，模型联合预测人数可变的 SMPL-X 人体集合，包括姿态、体型、面部表情与三维位置。

遮挡与截断会使人体入口线索缺失，而精细的手部姿态依赖局部图像证据。MACRO 围绕互补的解剖锚点组织人体发现与细化：头部和骨盆提供人体查询入口，门控双向状态空间模块传播可见区域之间的上下文，预测手腕则为局部手部细化提供几何锚点。整个流程共享稠密图像特征，保持单阶段推理。

本仓库提供模型实现、分阶段训练与评估代码、672/896 分辨率配置及单图 Demo。

## 🧩 方法

MACRO 的 DINOv2 编码器与迭代式 Human Perception Head（HPH）采用与 [Multi-HMR](https://github.com/naver/multi-hmr) 兼容的设计，围绕人体查询构建、局部手部细化与上下文建模引入三个模块。

整体流程：**稠密图像编码 → 多入口人体查询 → 门控上下文细化 → HPH 粗重建 → 手腕局部细化 → 跨入口去重**。

### Multi-Entry Human Querying

在稠密特征图上分别预测头部与骨盆入口的置信度和二维偏移，依据有效入口构建人体查询。查询融合图像特征、相机射线位置编码与可学习的入口类型嵌入，并采用与入口匹配的人体中心约定。互补入口使可见的头部或骨盆都能参与人体发现；网格重建后，根据预测骨盆的投影位置进行跨入口重复抑制，得到每个人的最终网格。

### Wrist-Centered HandAttn

以粗 SMPL-X 重建得到的左右手腕投影为几何锚点，从共享特征图中采样 **5×5 局部 token 窗口**。左右手共享单层轻量 Transformer 解码器，通过侧别嵌入区分，并以单个查询读取各自窗口中的局部证据。人体查询与双手描述共同预测手部旋转残差和双手共享的质量门控，仅更新 **30 个手部关节的旋转**，保留粗重建的身体姿态、体型与表情。

### Entry-Aware Context Mamba

在 HPH 交叉注意力之前，通过单层双向 Mamba 对图像上下文进行状态空间建模，并融合正向与反向扫描结果。模块结合图像上下文、有效人体查询和归一化的头部/骨盆入口分布，为每张图像预测一个标量门控权重，以门控残差控制上下文更新的强度。细化后的上下文参与后续人体解码，并通过人体重建目标联合优化。

## 📊 结果

在论文的统一评测中，MACRO 在 **16 项指标中的 15 项位列前三**。下表展示与已发布 Multi-HMR-896 权重的部分对比结果，检测阈值为 0.5；误差单位为毫米，F1 单位为百分比。

| 指标 | Multi-HMR-896 | MACRO-896 |
| :--- | ---: | ---: |
| 3DPW PVE ↓ | 87.9 | **82.3** |
| 3DPW MPJPE ↓ | 73.0 | **69.6** |
| 3DPW PA-MPJPE ↓ | 45.0 | **43.7** |
| AGORA NMVE ↓ | 79.4 | **71.7** |
| AGORA F1 ↑ | 89.2 | **92.6** |
| BEDLAM PA-PVE ↓ | 34.6 | **34.1** |

在 AGORA 的 **50–70% / 70–90% 遮挡区间**，召回率分别提升 **8.04 / 9.91 个百分点**。完整对比与消融见论文；对比模型采用各自的训练协议。

## 🛠️ 环境安装

使用配备 NVIDIA GPU、NVIDIA 驱动、CUDA Toolkit 11.8（`nvcc`）和 GCC/G++ 的 Linux 环境。以下命令从仓库根目录执行，`CUDA_HOME` 按实际工具链安装位置设置。

| 组件 | 版本 |
| :--- | :--- |
| Python | 3.9 |
| PyTorch | 2.0.1+cu118 |
| CUDA Toolkit / PyTorch CUDA runtime | 11.8 |
| NumPy / SciPy | 1.23.5 / 1.10.1 |
| mamba-ssm / causal-conv1d | 1.1.3.post1 / 1.1.1 |
| Triton / Transformers | 2.0.0 / 4.35.2 |

依次安装 PyTorch、基础依赖、causal-conv1d 和其余 Mamba 依赖：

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

每次打开新终端后，设置上述环境变量。该配置使用 EGL 渲染与 PyTorch 注意力实现；环境检查会校验依赖版本和模块导入，并执行 Mamba CUDA 前向与反向计算。

## 📁 资源与数据

从各提供方获取模型资源与数据集：[SMPL-X](https://smpl-x.is.tue.mpg.de/)、[SMPL](https://smpl.is.tue.mpg.de/)、[BEDLAM](https://bedlam.is.tue.mpg.de/)、[AGORA](https://agora.is.tue.mpg.de/)、[CUFFS](https://download.europe.naverlabs.com/ComputerVision/MultiHMR/CUFFS/)、[3DPW](https://virtualhumans.mpi-inf.mpg.de/3DPW/)。EHF 通过 SMPL-X 分发。DINOv2 权重、平均参数、回归器和顶点子集按以下结构放置：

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

路径通过 [utils/constants.py](utils/constants.py) 中的环境变量配置：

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

保留提供方的原始目录结构。BEDLAM、AGORA、EHF 和 3DPW 首次加载时会自动构建标注缓存。第 1–3 阶段在 BEDLAM + AGORA 上训练，第 4–5 阶段加入 CUFFS。评估使用 BEDLAM + AGORA + EHF + 3DPW；修改时保持数据集、划分和采样列表对齐。

## 🚀 使用

### 分阶段训练

依次运行以下五个阶段。B、A、C 分别表示 BEDLAM、AGORA 和 CUFFS。

| 配置 | 模块 | 数据 | 单卡 batch | 峰值学习率 | 迭代数 |
| :--- | :--- | :--- | ---: | ---: | ---: |
| [stage1_multientry_672.yaml](configs/stage1_multientry_672.yaml) | Multi-Entry | B+A | 12 | 5e-5 | 65000 |
| [stage2_handattn_672.yaml](configs/stage2_handattn_672.yaml) | Multi-Entry + HandAttn | B+A | 8 | 1e-5 | 30000 |
| [stage3_handattn_896.yaml](configs/stage3_handattn_896.yaml) | Multi-Entry + HandAttn | B+A | 4 | 3e-6 | 30000 |
| [stage4_cuffs_896.yaml](configs/stage4_cuffs_896.yaml) | Multi-Entry + HandAttn | B+A+C | 4 | 2e-6 | 8000 |
| [stage5_macro_896.yaml](configs/stage5_macro_896.yaml) | 完整 MACRO | B+A+C | 4 | 1e-6 | 6000 |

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

Batch size 为单卡批量。使用四张 GPU 时，五阶段的总 batch size 依次为 **48、32、16、16、16**。学习率采用绝对值，不随 GPU 数量自动缩放。每个阶段均采用线性 warm-up 和 cosine 衰减。2D 重投影损失在前三个 epoch 后逐步增加，HandAttn 辅助损失渐进引入。

第一阶段从 DINOv2 骨干权重开始。后续阶段从 `outputs/<stage>/checkpoints/<stage>_best.pt` 加载上一阶段的最佳检查点，并重新初始化优化器和调度器。各阶段共同优化所有已启用的可训练模块。

| 参数 | 行为 |
| :--- | :--- |
| `--pretrained /path/to/model.pt` | 覆盖该阶段的初始化检查点。 |
| `--resume /path/to/training_checkpoint.pt` | 恢复模型、优化器、调度器、scaler 和训练进度；优先于阶段初始化设置。 |

评估、导出和 Demo 使用对应阶段的配置。完整 MACRO 使用 `configs/stage5_macro_896.yaml`。

### 推理权重

使用与模型匹配的配置导出训练检查点：

```bash
python scripts/export_weights.py --checkpoint /path/to/training_checkpoint.pt \
  --config configs/stage5_macro_896.yaml --output checkpoints/macro_896.pt
```

推理权重包包含核心模型张量和模型配置，SMPL-X 张量从外部资源加载。评估与 Demo 均支持此格式；`--resume` 使用完整训练检查点。

### 评估

使用相互匹配的权重与配置；论文模型采用 896 分辨率。

```bash
python scripts/train.py --config configs/stage5_macro_896.yaml \
  --eval_only 1 --pretrained /path/to/macro.pt --pretrained_backbone 0 \
  --val_subsample 1 1 1 1 --val_n -1 -1 -1 -1 \
  --eval_det_thresh 0.5 --nms_kernel_size 3
```

### 单图 Demo

```bash
python scripts/demo.py --image /path/to/image.jpg \
  --checkpoint /path/to/macro.pt --config configs/stage5_macro_896.yaml \
  --output outputs/prediction.pt
```

Demo 将每个人的预测保存为 CPU 张量。默认视场角为 60 度，可通过 `--fov` 调整。

## 📖 引用

```bibtex
@inproceedings{macro2026,
    title={MACRO: Occlusion-Robust Single-Shot Whole-Body Mesh Recovery via Multi-Anchor Context Refinement},
    author={Chen, Yiming and Li, Quanfeng and Liu, Hongbin and Zhang, Nan},
    booktitle={Asian Conference on Computer Vision (ACCV)},
    year={2026}
}
```

## 🙏 致谢与许可

MACRO 基于 [Multi-HMR](https://github.com/naver/multi-hmr)、[DINOv2](https://github.com/facebookresearch/dinov2)、[Mamba](https://github.com/state-spaces/mamba) 和 SMPL-X 构建，感谢 BEDLAM、AGORA、CUFFS、EHF 和 3DPW 数据集提供方。

MACRO 原创内容及新增修改的版权归 **陈一鸣（Yiming Chen）** 所有，© 2026。非商业使用遵循 [LICENSE.txt](LICENSE.txt)。完整保留 [Multi-HMR 原始许可](licenses/Multi-HMR.txt) 和 [NOTICE.txt](NOTICE.txt) 中的第三方声明。外部数据集及模型资源遵循各自条款。
