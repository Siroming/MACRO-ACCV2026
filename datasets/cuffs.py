# Multi-HMR
# Copyright (c) 2024-present NAVER Corp.
# CC BY-NC-SA 4.0 license

import os
os.environ["PYOPENGL_PLATFORM"] = "egl"
os.environ["EGL_DEVICE_ID"] = "0"

import pickle
import random
import sys

import numpy as np
import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset

from utils.constants import CUFFS_DIR
from utils.image import (
    build_intrinsics_from_focal_princpt,
    horizontal_flip_image_and_intrinsics,
    normalize_rgb,
    resize_pad_square_and_intrinsics,
)

try:
    import numpy._core  # noqa: F401
except (ImportError, ModuleNotFoundError):
    import numpy.core as _np_core
    sys.modules["numpy._core"] = _np_core
    for _submod in ["multiarray", "numeric", "umath", "_multiarray_umath"]:
        try:
            _mod = __import__(f"numpy.core.{_submod}", fromlist=["*"])
            sys.modules[f"numpy._core.{_submod}"] = _mod
        except Exception:
            pass

ImageFile.LOAD_TRUNCATED_IMAGES = True


class CUFFS(Dataset):
    """Close-Up Frames of Full-body Subjects dataset.

    Load rendered images and SMPL-X annotations, update camera intrinsics
    during resizing and flipping, and extend shape vectors with the child beta.
    """

    def __init__(
        self,
        split="training",
        training=False,
        img_size=512,
        root_dir=CUFFS_DIR,
        force_build_dataset=0,
        n_iter=None,
        subsample=1,
        extension="jpg",
        crops=[0],
        flip=1,
        multi_entry_detection=0,
        res=None,
        n=-1,
    ):
        super().__init__()

        self.name = "cuffs"
        self.training = bool(training)
        self.img_size = int(img_size)
        self.n_iter = n_iter
        self.subsample = int(subsample)
        self.crops = crops
        self.flip = int(flip)
        self.multi_entry_detection = bool(multi_entry_detection)

        if split not in ["training", "train", "validation", "val", "test"]:
            raise AssertionError("CUFFS split must be one of training/train/validation/val/test")
        # `extension` is a global training argument shared by all mixed datasets.
        # CUFFS annotation keys already point to jpg files, so keep them as-is.

        self.root_dir = root_dir
        self.image_dir = root_dir
        self.split = split
        self.annot_file = os.path.join(self.root_dir, "cuffs_annots_240905.pkl")
        if not os.path.isfile(self.annot_file):
            raise FileNotFoundError(f"CUFFS annotation file not found: {self.annot_file}")

        if force_build_dataset:
            raise NotImplementedError("CUFFS annotations are expected to be provided as cuffs_annots_240905.pkl")

        with open(self.annot_file, "rb") as f:
            self.annots = pickle.load(f)

        self.imagenames = list(self.annots.keys())
        self.imagenames.sort()

        if n >= 0:
            self.imagenames = self.imagenames[:n]

        if self.subsample > 1:
            self.imagenames = [
                self.imagenames[k]
                for k in np.arange(0, len(self.imagenames), self.subsample).tolist()
            ]

    def __len__(self):
        if self.training:
            return self.n_iter
        return len(self.imagenames)

    def __repr__(self):
        return f"{self.name}: split={self.split} - N={len(self.imagenames)}"

    @staticmethod
    def _pad_shape(shape):
        shape = np.asarray(shape, dtype=np.float32).reshape(-1)
        if shape.shape[0] == 10:
            shape = np.concatenate([shape, np.zeros(1, dtype=np.float32)])
        return shape[:11].astype(np.float32)

    @classmethod
    def _normalize_human(cls, human):
        out = {}
        out["smplx_root_pose"] = np.asarray(human["smplx_root_pose"], dtype=np.float32).reshape(1, 3)
        out["smplx_body_pose"] = np.asarray(human["smplx_body_pose"], dtype=np.float32).reshape(21, 3)
        out["smplx_left_hand_pose"] = np.asarray(human["smplx_left_hand_pose"], dtype=np.float32).reshape(15, 3)
        out["smplx_right_hand_pose"] = np.asarray(human["smplx_right_hand_pose"], dtype=np.float32).reshape(15, 3)
        out["smplx_jaw_pose"] = np.asarray(human["smplx_jaw_pose"], dtype=np.float32).reshape(1, 3)
        out["smplx_leye_pose"] = np.asarray(human["smplx_leye_pose"], dtype=np.float32).reshape(1, 3)
        out["smplx_reye_pose"] = np.asarray(human["smplx_reye_pose"], dtype=np.float32).reshape(1, 3)
        out["smplx_shape"] = cls._pad_shape(human["smplx_shape"])
        out["smplx_transl"] = np.asarray(human["smplx_transl"], dtype=np.float32).reshape(3)
        out["smplx_gender"] = "neutral"
        return out

    @staticmethod
    def _flip_human(hum):
        flipped = hum.copy()

        flipped["smplx_transl"] = hum["smplx_transl"].copy()
        flipped["smplx_transl"][0] = -hum["smplx_transl"][0]

        root_pose = hum["smplx_root_pose"].copy()
        root_pose[:, 1:3] *= -1
        flipped["smplx_root_pose"] = root_pose

        jaw_pose = hum["smplx_jaw_pose"].copy()
        jaw_pose[:, 1:3] *= -1
        flipped["smplx_jaw_pose"] = jaw_pose

        body_pose = hum["smplx_body_pose"].copy()
        flip_pairs = ((0, 1), (3, 4), (6, 7), (9, 10), (12, 13), (15, 16), (17, 18), (19, 20))
        for left_idx, right_idx in flip_pairs:
            body_pose[left_idx, :], body_pose[right_idx, :] = (
                body_pose[right_idx, :].copy(),
                body_pose[left_idx, :].copy(),
            )
        body_pose[:, 1:3] *= -1
        flipped["smplx_body_pose"] = body_pose

        lhand = hum["smplx_left_hand_pose"].copy()
        rhand = hum["smplx_right_hand_pose"].copy()
        lhand[:, 1:3] *= -1
        rhand[:, 1:3] *= -1
        flipped["smplx_right_hand_pose"], flipped["smplx_left_hand_pose"] = lhand, rhand

        leye = hum["smplx_leye_pose"].copy()
        reye = hum["smplx_reye_pose"].copy()
        leye[:, 1:3] *= -1
        reye[:, 1:3] *= -1
        flipped["smplx_reye_pose"], flipped["smplx_leye_pose"] = leye, reye

        return flipped

    def __getitem__(self, idx):
        if self.training:
            idx = random.choices(range(len(self.imagenames)))[0]

        imagename = self.imagenames[int(idx)]
        raw_annot = self.annots[imagename]
        annot = {
            "imagename": imagename,
            "focal": np.asarray(raw_annot["focal"], dtype=np.float32).reshape(2),
            "princpt": np.asarray(raw_annot["princpt"], dtype=np.float32).reshape(2),
            "humans": [self._normalize_human(h) for h in raw_annot["humans"]],
        }

        img_path = os.path.join(self.image_dir, imagename)
        img_pil = Image.open(img_path)
        if img_pil.mode != "RGB":
            img_pil = img_pil.convert("RGB")
        K = build_intrinsics_from_focal_princpt(annot["focal"].copy(), annot["princpt"].copy())

        flip = self.flip and random.choice([0, 1]) and self.training
        if flip:
            img_pil, K = horizontal_flip_image_and_intrinsics(img_pil, K)

        crop = random.choice(self.crops) if self.training else 0
        if crop == 0:
            img_pil, K = resize_pad_square_and_intrinsics(img_pil, K, self.img_size)
        else:
            raise NameError(f"Unknown crop type: {crop}")

        img_array = normalize_rgb(np.asarray(img_pil), imagenet_normalization=1)

        humans = [hum for hum in annot["humans"] if (not self.training or hum["smplx_transl"][-1] > 0.01)]
        humans.sort(key=lambda hum: float(hum["smplx_transl"][-1]))
        for hum in humans:
            hum["smplx_gender_id"] = np.asarray(0)

        if flip:
            humans = [self._flip_human(hum) for hum in humans]

        annot_out = {
            "imagename": imagename,
            "K": K,
            "humans": humans,
        }
        return img_array, annot_out
