# Multi-HMR
# Copyright (c) 2024-present NAVER Labs Europe.
# CC BY-NC-SA 4.0 license

import torch
from torch import nn
import os

class Dinov2Backbone(nn.Module):
    def __init__(self, name='dinov2_vitb14', pretrained=False, *args, **kwargs):
        super().__init__()
        self.name = name

        # Map model name to checkpoint filename
        model_files = {
            'dinov2_vits14': 'dinov2_vits14_pretrain.pth',
            'dinov2_vitb14': 'dinov2_vitb14_pretrain.pth',
            'dinov2_vitl14': 'dinov2_vitl14_pretrain.pth',
            'dinov2_vitg14': 'dinov2_vitg14_pretrain.pth',
        }

        if name not in model_files:
            raise RuntimeError(f"Unknown DINOv2 model: {name}")

        # Import the backbone architecture from vendor/dinov2_repo.
        import sys
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        dinov2_path = os.path.join(project_root, 'vendor', 'dinov2_repo')
        dinov2_path = os.environ.get('DINOV2_REPO', dinov2_path)
        if not os.path.isfile(os.path.join(dinov2_path, 'dinov2', 'models', 'vision_transformer.py')):
            raise FileNotFoundError('Install the official DINOv2 repository and set DINOV2_REPO; see README.md.')
        sys.path.insert(0, dinov2_path)

        from dinov2.models.vision_transformer import (
            vit_small,
            vit_base,
            vit_large,
            vit_giant2,
        )

        # Create the backbone architecture for the selected model.
        # DINOv2 backbone: img_size=518, patch_size=14, num_register_tokens=0.
        if name == 'dinov2_vits14':
            self.encoder = vit_small(patch_size=14, img_size=518, num_register_tokens=0)
        elif name == 'dinov2_vitb14':
            self.encoder = vit_base(patch_size=14, img_size=518, num_register_tokens=0)
        elif name == 'dinov2_vitl14':
            self.encoder = vit_large(patch_size=14, img_size=518, num_register_tokens=0)
        elif name == 'dinov2_vitg14':
            self.encoder = vit_giant2(patch_size=14, img_size=518, num_register_tokens=0)
        else:
            raise RuntimeError(f"Unknown DINOv2 model: {name}")

        # Load local DINOv2 weights when pretrained=True.
        # Full-model checkpoints include the backbone weights.
        # Set pretrained=False when loading a full-model checkpoint.
        if pretrained:
            local_ckpt_dir = os.path.join(project_root, 'checkpoints')
            local_ckpt_path = os.path.join(local_ckpt_dir, model_files[name])

            if os.path.isfile(local_ckpt_path):
                print(f"Loading DINOv2 pretrained weights from: {local_ckpt_path}")
                state_dict = torch.load(local_ckpt_path, map_location='cpu')
                self.encoder.load_state_dict(state_dict, strict=False)
            else:
                raise FileNotFoundError(f"DINOv2 pretrained weights required: {local_ckpt_path}")
        else:
            print(f"DINOv2 {name} model created without pretrained weights")
            print("(Backbone weights will be loaded from Multi-HMR checkpoint)")

        self.patch_size = self.encoder.patch_size
        self.embed_dim = self.encoder.embed_dim

    def forward(self, x):
        """
        Encode a RGB image using a ViT-backbone
        Args:
            - x: torch.Tensor of shape [bs,3,w,h]
        Return:
            - y: torch.Tensor of shape [bs,k,d] - image in patchified mode
        """
        assert len(x.shape) == 4
        y = self.encoder.get_intermediate_layers(x)[0] # ViT-L+896x896: [bs,4096,1024] - [bs,nb_patches,emb]
        return y
