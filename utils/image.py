# Multi-HMR
# Copyright (c) 2024-present NAVER Corp.
# CC BY-NC-SA 4.0 license


import numpy as np
import torch
from PIL import Image, ImageOps

IMG_NORM_MEAN = [0.485, 0.456, 0.406]
IMG_NORM_STD = [0.229, 0.224, 0.225]

try:
    RESAMPLE_BICUBIC = Image.Resampling.BICUBIC
except AttributeError:
    RESAMPLE_BICUBIC = Image.BICUBIC


def normalize_rgb(img, imagenet_normalization=True):
    """
    Args:
        - img: np.array - (W,H,3) - np.uint8 - 0/255
    Return:
        - img: np.array - (3,W,H) - np.float - -3/3
    """
    img = img.astype(np.float32) / 255.
    img = np.transpose(img, (2,0,1))
    if imagenet_normalization:
        img = (img - np.asarray(IMG_NORM_MEAN).reshape(3,1,1)) / np.asarray(IMG_NORM_STD).reshape(3,1,1)
    img = img.astype(np.float32)
    return img

def denormalize_rgb(img, imagenet_normalization=True):
    """
    Args:
        - img: np.array - (3,W,H) - np.float - -3/3
    Return:
        - img: np.array - (W,H,3) - np.uint8 - 0/255
    """
    if imagenet_normalization:
        img = (img * np.asarray(IMG_NORM_STD).reshape(3,1,1)) + np.asarray(IMG_NORM_MEAN).reshape(3,1,1)
    img = np.transpose(img, (1,2,0)) * 255.
    img = img.astype(np.uint8)
    return img


def build_intrinsics_from_focal_princpt(focal, princpt):
    """Build a 3x3 camera intrinsic matrix in the current image pixel space."""
    K = np.eye(3, dtype=np.float32)
    focal = np.asarray(focal, dtype=np.float32).reshape(-1)
    princpt = np.asarray(princpt, dtype=np.float32).reshape(-1)
    K[0, 0] = float(focal[0])
    K[1, 1] = float(focal[1])
    K[0, 2] = float(princpt[0])
    K[1, 2] = float(princpt[1])
    return K


def horizontal_flip_image_and_intrinsics(img_pil, K):
    """Mirror image horizontally and update the camera principal point."""
    flipped = ImageOps.mirror(img_pil)
    width, _ = img_pil.size
    K_flip = np.asarray(K, dtype=np.float32).copy()
    K_flip[0, 2] = float(width) - K_flip[0, 2]
    return flipped, K_flip


def resize_pad_square_and_intrinsics(img_pil, K, img_size, fill=0):
    """Resize with aspect ratio preserved, then pad to a square image."""
    width, height = img_pil.size
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size: {(width, height)}")

    scale = float(img_size) / float(max(width, height))
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    resized = img_pil.resize((new_w, new_h), RESAMPLE_BICUBIC)

    if resized.mode == "RGB":
        fill_color = (fill, fill, fill)
    else:
        fill_color = fill
    canvas = Image.new(resized.mode, (int(img_size), int(img_size)), fill_color)
    pad_left = max(0, (int(img_size) - new_w) // 2)
    pad_top = max(0, (int(img_size) - new_h) // 2)
    canvas.paste(resized, (pad_left, pad_top))

    scale_x = float(new_w) / float(width)
    scale_y = float(new_h) / float(height)
    K_out = np.asarray(K, dtype=np.float32).copy()
    K_out[0, 0] *= scale_x
    K_out[1, 1] *= scale_y
    K_out[0, 2] = K_out[0, 2] * scale_x + float(pad_left)
    K_out[1, 2] = K_out[1, 2] * scale_y + float(pad_top)
    return canvas, K_out


def unpatch(data, patch_size=14, c=3, img_size=224):

    if len(data.shape) == 2:
        c=1
        data = data[:,:,None].repeat([1,1,patch_size**2])

    B,N,HWC = data.shape
    HW = patch_size**2
    c = int(HWC / HW)
    h = w = int(N**.5)
    p = q = int(HW**.5)
    data = data.reshape([B,h,w,p,q,c])
    data = torch.einsum('nhwpqc->nchpwq', data)
    return data.reshape([B,c,img_size,img_size])
