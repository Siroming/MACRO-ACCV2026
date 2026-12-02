# Multi-HMR
# Copyright (c) 2024-present NAVER Corp.
# CC BY-NC-SA 4.0 license

import torch
from torch import nn
from torch import nn
import smplx
import torch
import numpy as np
import utils
from utils import inverse_perspective_projection, perspective_projection
import roma
import pickle
import os
from utils.constants import SMPLX_DIR

class SMPL_Layer(nn.Module):
    """
    Extension of the SMPL Layer with information about the camera for (inverse) projection the camera plane.
    """
    def __init__(self, 
                 type='smplx', 
                 gender='neutral', 
                 num_betas=10,
                 kid=False,
                 person_center=None,
                 *args, 
                 **kwargs,
                 ):
        super().__init__()

        # Args
        assert type == 'smplx'
        self.type = type
        self.kid = kid
        self.num_betas = num_betas
        self.bm_x = smplx.create(SMPLX_DIR, 'smplx', gender=gender, use_pca=False, flat_hand_mean=True, num_betas=num_betas)

        # Primary keypoint - root
        self.joint_names = eval(f"utils.get_{self.type}_joint_names")()
        self.person_center = person_center
        self.person_center_idx = None
        if self.person_center is not None:
            self.person_center_idx = self.joint_names.index(self.person_center)

    def forward(self,
                pose, shape,
                loc, dist, transl,
                K,
                expression=None, # facial expression
                person_center_idx_override=None,
                ):
        """Generate SMPL-X meshes and joints in camera coordinates.

    Args:
        pose: Root, body, hand, and jaw axis-angle rotations [bs, 53, 3].
        shape: Shape coefficients [bs, num_betas] or [bs, num_betas + 1].
        loc: Image-space person-center coordinates [bs, 2].
        dist: Person-center depth in meters [bs, 1].
        transl: Camera-space person-center translation [bs, 3].
        K: Camera intrinsic matrices [bs, 3, 3].

    Returns:
        A dictionary of mesh, joint, rotation, and translation tensors.
    """

        if loc is not None and dist is not None:
            assert pose.shape[0] == shape.shape[0] == loc.shape[0] == dist.shape[0]
        if self.type == 'smpl':
            assert len(pose.shape) == 3 and list(pose.shape[1:]) == [24,3]
        elif self.type == 'smplx':
            assert len(pose.shape) == 3 and list(pose.shape[1:]) == [53,3] # Root, body, left hand, right hand, and jaw axis-angle rotations.
        else:
            raise NameError
        assert len(shape.shape) == 2 and (list(shape.shape[1:]) == [self.num_betas] or list(shape.shape[1:]) == [self.num_betas+1])
        if loc is not None and dist is not None:
            assert len(loc.shape) == 2 and list(loc.shape[1:]) == [2]
            assert len(dist.shape) == 2 and list(dist.shape[1:]) == [1]

        bs = pose.shape[0]

        out = {}

        # No humans
        if bs == 0:
            return {}

        # Low dimensional parameters        
        kwargs_pose = {
            'betas': shape,
        }
        kwargs_pose['global_orient'] = self.bm_x.global_orient.repeat(bs,1)
        kwargs_pose['body_pose'] = pose[:,1:22].flatten(1)
        kwargs_pose['left_hand_pose'] = pose[:,22:37].flatten(1)
        kwargs_pose['right_hand_pose'] = pose[:,37:52].flatten(1)
        kwargs_pose['jaw_pose'] = pose[:,52:53].flatten(1)

        if expression is not None:
            kwargs_pose['expression'] = expression.flatten(1) # [bs,10]
        else:
            kwargs_pose['expression'] = self.bm_x.expression.repeat(bs,1)

        # Use the model eye-pose parameters.
        kwargs_pose['leye_pose'] = self.bm_x.leye_pose.repeat(bs,1)
        kwargs_pose['reye_pose'] = self.bm_x.reye_pose.repeat(bs,1)        

        # Forward using the parametric 3d model SMPL-X layer
        output = self.bm_x(**kwargs_pose)
        verts = output.vertices
        j3d = output.joints # 45 joints
        R = roma.rotvec_to_rotmat(pose[:,0])

        # Apply global orientation on 3D points
        pelvis = j3d[:,[0]]
        j3d = (R.unsqueeze(1) @ (j3d - pelvis).unsqueeze(-1)).squeeze(-1)

        # Apply global orientation on 3D points - bis
        verts = (R.unsqueeze(1) @ (verts - pelvis).unsqueeze(-1)).squeeze(-1)

        # Location of the person in 3D
        if transl is None:
            if K.dtype == torch.float16:
                # Compute inverse projection in float32, then restore float16.
                transl = inverse_perspective_projection(loc.unsqueeze(1).float(), K.float(), dist.unsqueeze(1).float())[:,0]    
                transl = transl.half()
            else:
                transl = inverse_perspective_projection(loc.unsqueeze(1), K, dist.unsqueeze(1))[:,0]

        # Updating transl if we choose a certain person center
        transl_up = transl.clone()

        # Definition of the translation depend on the args: 1) vanilla SMPL - 2) computed from a given joint
        active_person_center_idx = self.person_center_idx
        if person_center_idx_override is not None:
            if isinstance(person_center_idx_override, torch.Tensor):
                active_person_center_idx = person_center_idx_override.to(j3d.device).long()
            else:
                active_person_center_idx = int(person_center_idx_override)

        if active_person_center_idx is None:
            # Add pelvis to transl - standard way for SMPLX layer
            transl_up = transl_up + pelvis[:,0]
        else:
            # Center around the joint because teh translation is computed from this joint
            if isinstance(active_person_center_idx, torch.Tensor):
                batch_idx = torch.arange(bs, device=j3d.device)
                person_center = j3d[batch_idx, active_person_center_idx].unsqueeze(1)
            else:
                person_center = j3d[:, [active_person_center_idx]]
            verts = verts - person_center
            j3d = j3d - person_center

        # Moving into the camera coordinate system
        j3d_cam = j3d + transl_up.unsqueeze(1)
        verts_cam = verts + transl_up.unsqueeze(1)

        # Validate camera-space joints before projection.
        if torch.isinf(j3d_cam).any():
            print(f"[DEBUG-SMPL] j3d_cam has Inf before projection!")
            print(f"[DEBUG-SMPL] j3d_cam inf count: {torch.isinf(j3d_cam).sum()}")
            print(f"[DEBUG-SMPL] transl_up: {transl_up}")
            print(f"[DEBUG-SMPL] j3d range: [{j3d.min()}, {j3d.max()}]")

        # Ensure z coordinates are positive to avoid projection issues.
        # Use out-of-place updates to keep autograd history valid.
        z_min = 1e-3
        j3d_z = torch.clamp(j3d_cam[..., 2:3], min=z_min)
        verts_z = torch.clamp(verts_cam[..., 2:3], min=z_min)
        j3d_cam = torch.cat([j3d_cam[..., :2], j3d_z], dim=-1)
        verts_cam = torch.cat([verts_cam[..., :2], verts_z], dim=-1)

        # Also clamp any inf values
        if torch.isinf(j3d_cam).any():
            j3d_cam = torch.clamp(j3d_cam, min=-1e6, max=1e6)
            verts_cam = torch.clamp(verts_cam, min=-1e6, max=1e6)

        # Projection in camera plane
        j2d = perspective_projection(j3d_cam, K)
        v2d = perspective_projection(verts_cam, K)

        out.update({
            'v3d': verts_cam, # in 3d camera space
            'j3d': j3d_cam, # in 3d camera space
            'j2d': j2d, 
            'v2d': v2d, 
            'transl': transl, # translation of the primary keypoint
            'transl_pelvis': j3d_cam[:,[0]], # root=pelvis
        })

        return out
