# Multi-HMR
# Copyright (c) 2024-present NAVER Corp.
# CC BY-NC-SA 4.0 license

import numpy as np
import math
import torch

OPENCV_TO_OPENGL_CAMERA_CONVENTION = np.array([[1, 0, 0, 0],
                                               [0, -1, 0, 0],
                                               [0, 0, -1, 0],
                                               [0, 0, 0, 1]])

def perspective_projection(x, K):
    """Project camera-space 3D points using camera intrinsics.

    Args:
        x: Camera-space points with shape [bs, N, 3].
        K: Camera intrinsic matrices with shape [bs, 3, 3].
    """
    # Compute projection in float32 to avoid fp16 overflow in AMP contexts.
    in_dtype = x.dtype
    x32 = x.float()
    K32 = K.float()

    # Avoid division by zero while preserving sign of depth.
    z = x32[:, :, -1:].clone()
    eps = 1e-4
    z_sign = torch.where(z >= 0, torch.ones_like(z), -torch.ones_like(z))
    z_safe = torch.where(torch.abs(z) < eps, z_sign * eps, z)

    y = x32 / z_safe
    y = torch.einsum('bij,bkj->bki', K32, y)  # (bs, N, 3)

    result = y[:, :, :2]
    result = torch.nan_to_num(result, nan=0.0, posinf=1e4, neginf=-1e4)
    result = torch.clamp(result, min=-1e4, max=1e4)
    return result.to(in_dtype)


def inverse_perspective_projection(points, K, distance):
    """
    This function computes the inverse perspective projection of a set of points given an estimated distance.
    Input:
        points (bs, N, 2): 2D points
        K (bs,3,3): camera intrinsics params
        distance (bs, N, 1): distance in the 3D world
    Similar to:
        - pts_l_norm = cv2.undistortPoints(np.expand_dims(pts_l, axis=1), cameraMatrix=K_l, distCoeffs=None)
    """
    # Compute in float32 to avoid fp16 overflow in AMP contexts.
    in_dtype = points.dtype
    points32 = points.float()
    K32 = K.float()

    # Apply camera intrinsics.
    points_h = torch.cat([points32, torch.ones_like(points32[..., :1])], -1)
    rays = torch.einsum('bij,bkj->bki', torch.linalg.inv(K32), points_h)

    # Apply perspective distortion.
    if distance is None:
        return rays.to(in_dtype)

    distance32 = distance.float()
    distance32 = torch.nan_to_num(distance32, nan=1.0, posinf=1e4, neginf=1e-3)
    distance32 = torch.clamp(distance32, min=1e-3, max=1e4)
    points3d = rays * distance32
    points3d = torch.nan_to_num(points3d, nan=0.0, posinf=1e4, neginf=-1e4)
    points3d = torch.clamp(points3d, min=-1e4, max=1e4)
    return points3d.to(in_dtype)

def get_focalLength_from_fieldOfView(fov=60, img_size=512):
    """Compute focal length from the image field of view.

    Args:
        fov: Field of view in degrees.
        img_size: Image size in pixels.
    """
    focal = img_size / (2 * np.tan(np.radians(fov) /2))
    return focal

def focal_length_normalization(x, f, fovn=60, img_size=448):
    """
    Section 3.1 of https://arxiv.org/pdf/1904.02028.pdf
    E = (fn/f) * E' where E is 1/d
    """
    fn = get_focalLength_from_fieldOfView(fov=fovn, img_size=img_size)
    y = x * (fn/f)
    return y

def undo_focal_length_normalization(y, f, fovn=60, img_size=448):
    """
    Undo focal_length_normalization()
    """
    fn = get_focalLength_from_fieldOfView(fov=fovn, img_size=img_size)
    x = y * (f/fn)
    return x

EPS_LOG = 1e-10
def log_depth(x, eps=EPS_LOG):
    """
    Move depth to log space
    """
    return torch.log(x + eps)

def undo_log_depth(y, eps=EPS_LOG):
    """
    Undo log_depth()
    """
    # Clamp y to avoid extreme values after exp
    y = torch.clamp(y, min=-10, max=10)
    return torch.exp(y) - eps
