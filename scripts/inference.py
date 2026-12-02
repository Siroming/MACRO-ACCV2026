# Copyright (c) 2026 Yiming Chen (MACRO contributions).
# See LICENSE.txt and NOTICE.txt for terms and third-party notices.

"""Single-model inference helpers. Checkpoints are supplied by the user."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch
import yaml
from core.macro import MACRO
from scripts.checkpoints import checkpoint_config, checkpoint_state, load_model_state, merge_model_config
from utils import normalize_rgb, get_focalLength_from_fieldOfView

def load_config(path):
    if path is None:
        return {}
    with open(path, "r", encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    return cfg if cfg is not None else {}

def open_image(img_path, img_size, device=torch.device('cuda')):
    """ Open image at path, resize and pad """

    # Open and reshape
    img_pil = Image.open(img_path).convert('RGB')
    aspect_ratio = img_pil.width / img_pil.height

    # keep the original image with padding for visualisation
    img_pil_full = img_pil.copy()


    # Resize while keeping aspect ratio
    img_pil = ImageOps.contain(img_pil, (img_size,img_size)) # keep the same aspect ratio

    # Keep a copy for visualisations.
    img_pil_bis = ImageOps.pad(img_pil.copy(), size=(img_size,img_size), color=(255, 255, 255))
    img_pil = ImageOps.pad(img_pil, size=(img_size,img_size)) # pad with zero on the smallest side

    # Go to numpy 
    resize_img = np.asarray(img_pil)

    # Normalize and go to torch.
    resize_img = normalize_rgb(resize_img)
    x = torch.from_numpy(resize_img).unsqueeze(0).to(device)
    return x, img_pil_full

def get_camera_parameters(img_size, fov=60, p_x=None, p_y=None, device=torch.device('cuda')):
    """ Given image size, fov and principal point coordinates, return K the camera parameter matrix"""
    K = torch.eye(3)
    # Get focal length.
    focal = get_focalLength_from_fieldOfView(fov=fov, img_size=img_size)
    K[0,0], K[1,1] = focal, focal

    # Set principal point
    if p_x is not None and p_y is not None:
            K[0,-1], K[1,-1] = p_x * img_size, p_y * img_size
    else:
            K[0,-1], K[1,-1] = img_size//2, img_size//2

    # Add batch dimension
    K = K.unsqueeze(0).to(device)
    return K

def load_model(model_name=None, device=torch.device('cuda'), ckpt_path=None, model_impl='macro', config_path=None):
    if model_impl not in ('auto', 'macro'):
        raise ValueError('This release supports only MACRO.')
    if not ckpt_path or not Path(ckpt_path).is_file():
        raise FileNotFoundError('Supply an existing local checkpoint; weights are not bundled.')
    checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    config = load_config(config_path)
    if not checkpoint_config(checkpoint) and not config:
        raise ValueError('Provide checkpoint model arguments or --config.')
    kwargs = merge_model_config(checkpoint, config)
    kwargs['pretrained_backbone'] = False
    kwargs['type'] = kwargs.get('body_model', 'smplx')
    model = MACRO(**kwargs).to(device)
    load_model_state(model, checkpoint_state(checkpoint))
    return model.eval(), 'macro'
