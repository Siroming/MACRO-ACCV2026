# Copyright (c) 2026 Yiming Chen (MACRO contributions).
# See LICENSE.txt and NOTICE.txt for terms and third-party notices.

# MACRO contribution notes
# MACRO loss extensions: local refinement supervision, residual penalties,
# hand-gate regularization, and gradual activation of refinement losses.
# Existing upstream attribution and license notices are retained below.

# Multi-HMR
# Copyright (c) 2024-present NAVER Corp.
# CC BY-NC-SA 4.0 license

import torch
from argparse import ArgumentParser
from torch.nn import functional as F


def _neg_loss(pred, gt):
  '''
  Code modified from: https://github.com/xingyizhou/CenterNet/blob/4c50fd3a46bdf63dbf2082c5cbb3458d39579e6c/src/lib/models/losses.py#L42
    Compute the CornerNet-style modified focal loss.
    Arguments:
      pred (batch x c x h x w)
      gt_regr (batch x c x h x w)

  '''
  assert pred.shape == gt.shape

  pos_inds = gt.eq(1).float()
  neg_inds = gt.lt(1).float()

  neg_weights = torch.pow(1 - gt, 4)

  loss = 0

  eps = 1e-7

  pos_loss = torch.log(pred + eps) * torch.pow(1 - pred, 2) * pos_inds
  neg_loss = torch.log(1 - pred + eps) * torch.pow(pred, 2) * neg_weights * neg_inds

  num_pos  = pos_inds.float().sum()
  pos_loss = pos_loss.sum()
  neg_loss = neg_loss.sum()

  if num_pos == 0:
    loss = loss - neg_loss
  else:
    loss = loss - (pos_loss + neg_loss) / num_pos
  return loss


def _indexed_j2d_l1(pred_j2d, gt_j2d, joint_idx, img_size):
    """Compute masked L1 for a selected joint subset in image space."""
    if joint_idx is None:
        return pred_j2d.new_tensor(0.0)
    if isinstance(joint_idx, torch.Tensor):
        if joint_idx.numel() == 0:
            return pred_j2d.new_tensor(0.0)
        idx = joint_idx.long().to(pred_j2d.device)
    else:
        if len(joint_idx) == 0:
            return pred_j2d.new_tensor(0.0)
        idx = torch.as_tensor(joint_idx, dtype=torch.long, device=pred_j2d.device)
    idx = idx[idx < pred_j2d.shape[1]]
    idx = idx[idx < gt_j2d.shape[1]]
    if idx.numel() == 0:
        return pred_j2d.new_tensor(0.0)

    pred_sel = pred_j2d.index_select(1, idx)
    gt_sel = gt_j2d.index_select(1, idx)
    visible = ((gt_sel > 0).int() * (gt_sel < img_size).int()).sum(-1) == 2
    visible_idx = torch.where(visible)
    if visible_idx[0].numel() == 0:
        return pred_j2d.new_tensor(0.0)
    return (pred_sel[visible_idx] - gt_sel[visible_idx]).abs().sum(-1).mean(0)


class Loss(torch.nn.Module):
    def __init__(self, parser_args, *args, **kwargs):
        super().__init__()
        self.parser_args = parser_args
        self.debug_counter = 0  

    def forward(self, y_hat, y, epoch=None, img_size=None):
        if epoch is None:
            epoch = 0

        # Detection
        gt_scores = (y['scores'] >= 1).to(int)
        if gt_scores.ndim == 3:
            gt_scores = gt_scores.unsqueeze(-1)
        bce = _neg_loss(y_hat['scores'], gt_scores)
        reg_offset = (y_hat['offset'] - y['offset']).abs().sum(-1).mean(0)

        # Clamp offset loss to prevent explosion
        reg_offset = torch.clamp(reg_offset, max=10.0)

        # SMPL-X params
        reg_rotmat = (y_hat['rotmat'] - y['rotmat']).abs().sum([1,2,3]).mean(0) # root/body/hands/jaw
        if y_hat['rotmat'].shape[1] > 52 and y['rotmat'].shape[1] > 52:
            reg_jaw_rotmat = (y_hat['rotmat'][:,52] - y['rotmat'][:,52]).abs().sum([1,2]).mean(0)
        else:
            reg_jaw_rotmat = reg_rotmat.new_tensor(0.0)
        shape_dim = min([y_hat['shape'].shape[1], y['shape'].shape[1]])
        reg_shape = (y_hat['shape'][:,:shape_dim] - y['shape'][:,:shape_dim]).abs().sum(-1).mean(0)
        reg_dist = (y_hat['dist_postprocessed'].squeeze(1) - y['dist_postprocessed']).abs().mean(0)
        reg_transl = (y_hat['transl'] - y['transl']).abs().sum(-1).mean(0)
        reg_expression = y_hat['expression'].abs().sum(-1).mean(0) if 'expression' in y_hat else reg_rotmat.new_tensor(0.0)

        # 3D points

        pelvis, pelvis_hat = y['transl_pelvis'].reshape(-1,1,3), y_hat['transl_pelvis'].reshape(-1,1,3)
        j3d, j3d_hat = y['j3d'] - pelvis, y_hat['j3d'] - pelvis_hat
        v3d, v3d_hat = y['v3d'] - pelvis, y_hat['v3d'] - pelvis_hat
        reg_j3d = (j3d - j3d_hat).abs().sum(-1).mean(-1).mean(0)
        reg_v3d = (v3d - v3d_hat).abs().sum(-1).mean(-1).mean(0)

        # 2D reprojection
        idx_v2d = torch.where(((y['v2d'] > 0).int() * (y['v2d'] < img_size).int()).sum(-1) == 2)
        reg_v2d = (y_hat['v2d'][idx_v2d[0],idx_v2d[1]] - y['v2d'][idx_v2d[0],idx_v2d[1]]).abs().sum(-1).mean(0)
        idx_j2d = torch.where(((y['j2d'] > 0).int() * (y['j2d'] < img_size).int()).sum(-1) == 2)
        reg_j2d = (y_hat['j2d'][idx_j2d[0],idx_j2d[1]] - y['j2d'][idx_j2d[0],idx_j2d[1]]).abs().sum(-1).mean(0)

        # HandAttn auxiliary refinement losses.
        reg_part_hand_j2d = reg_j2d.new_tensor(0.0)
        reg_part_refine_delta = reg_j2d.new_tensor(0.0)
        reg_part_refine_hand_gate = reg_j2d.new_tensor(0.0)
        context_mamba_gate_mean = reg_j2d.new_tensor(0.0)
        if "part_refine_hand_j2d" in y_hat:
            reg_part_hand_j2d = _indexed_j2d_l1(
                pred_j2d=y_hat["j2d"],
                gt_j2d=y["j2d"],
                joint_idx=y_hat.get("part_refine_hand_joint_idx", None),
                img_size=img_size,
            )
        if "part_refine_hand_delta" in y_hat:
            reg_part_refine_delta = reg_part_refine_delta + y_hat["part_refine_hand_delta"].abs().mean()
        if "part_refine_hand_gate_logit" in y_hat:
            reg_part_refine_hand_gate = torch.sigmoid(
                y_hat["part_refine_hand_gate_logit"]
            ).mean()
        elif "part_refine_hand_gate" in y_hat:
            reg_part_refine_hand_gate = y_hat["part_refine_hand_gate"].mean()
        if "context_mamba_gate_mean" in y_hat:
            context_mamba_gate_mean = y_hat["context_mamba_gate_mean"]

        # handle nan/inf
        bce = torch.nan_to_num(bce, nan=0.0, posinf=0.0, neginf=0.0)
        reg_offset = torch.nan_to_num(reg_offset, nan=0.0, posinf=0.0, neginf=0.0)
        reg_rotmat = torch.nan_to_num(reg_rotmat, nan=0.0, posinf=0.0, neginf=0.0)
        reg_jaw_rotmat = torch.nan_to_num(reg_jaw_rotmat, nan=0.0, posinf=0.0, neginf=0.0)
        reg_shape = torch.nan_to_num(reg_shape, nan=0.0, posinf=0.0, neginf=0.0)
        reg_dist = torch.nan_to_num(reg_dist, nan=0.0, posinf=0.0, neginf=0.0)
        reg_transl = torch.nan_to_num(reg_transl, nan=0.0, posinf=0.0, neginf=0.0)
        reg_expression = torch.nan_to_num(reg_expression, nan=0.0, posinf=0.0, neginf=0.0)
        reg_j3d = torch.nan_to_num(reg_j3d, nan=0.0, posinf=0.0, neginf=0.0)
        reg_v3d = torch.nan_to_num(reg_v3d, nan=0.0, posinf=0.0, neginf=0.0)
        reg_j2d = torch.nan_to_num(reg_j2d, nan=0.0, posinf=0.0, neginf=0.0)
        reg_v2d = torch.nan_to_num(reg_v2d, nan=0.0, posinf=0.0, neginf=0.0)
        reg_part_hand_j2d = torch.nan_to_num(reg_part_hand_j2d, nan=0.0, posinf=0.0, neginf=0.0)
        reg_part_refine_delta = torch.nan_to_num(
            reg_part_refine_delta, nan=0.0, posinf=0.0, neginf=0.0
        )
        reg_part_refine_hand_gate = torch.nan_to_num(
            reg_part_refine_hand_gate, nan=0.0, posinf=0.0, neginf=0.0
        )
        context_mamba_gate_mean = torch.nan_to_num(context_mamba_gate_mean, nan=0.0, posinf=0.0, neginf=0.0)

        # total
        total_loss = self.parser_args.alpha_bce * bce +\
                     self.parser_args.alpha_offset * reg_offset +\
                     self.parser_args.alpha_rotmat * reg_rotmat +\
                     self.parser_args.alpha_shape * reg_shape +\
                     self.parser_args.alpha_dist * reg_dist +\
                     self.parser_args.alpha_transl * reg_transl +\
                     self.parser_args.alpha_j3d * reg_j3d +\
                     self.parser_args.alpha_v3d * reg_v3d
        total_loss += getattr(self.parser_args, 'alpha_jaw_rotmat', 0.0) * reg_jaw_rotmat
        total_loss += getattr(self.parser_args, 'alpha_expression', 0.0) * reg_expression
        two_d_weight = 0.0
        if epoch >= self.parser_args.start_2d_epoch:
            ramp_2d_epochs = max(1, int(getattr(self.parser_args, 'ramp_2d_epochs', 1)))
            # Ramp up the 2D reprojection loss weights.
            two_d_weight = min(1.0, float(epoch - self.parser_args.start_2d_epoch + 1) / float(ramp_2d_epochs))
            total_loss += two_d_weight * (
                self.parser_args.alpha_j2d * reg_j2d + self.parser_args.alpha_v2d * reg_v2d
            )

        part_refine_weight = 0.0
        if epoch >= int(getattr(self.parser_args, "part_refine_start_epoch", 0)):
            ramp_epochs = max(1, int(getattr(self.parser_args, "part_refine_ramp_epochs", 1)))
            part_refine_weight = min(
                1.0,
                float(epoch - int(getattr(self.parser_args, "part_refine_start_epoch", 0)) + 1)
                / float(ramp_epochs),
            )
            total_loss += part_refine_weight * (
                float(getattr(self.parser_args, "alpha_part_refine_hand_j2d", 0.0)) * reg_part_hand_j2d
                + float(getattr(self.parser_args, "alpha_part_refine_delta", 0.0)) * reg_part_refine_delta
                + float(getattr(self.parser_args, "alpha_part_refine_hand_gate", 0.0))
                * reg_part_refine_hand_gate
            )

        # dict for tensorboard
        dict_loss = {
           'total': total_loss,
            'bce': bce,
            'offset': reg_offset,
            'rotmat': reg_rotmat,
            'jaw_rotmat': reg_jaw_rotmat,
            'shape': reg_shape,
            'dist': reg_dist,
            'transl': reg_transl,
            'expression': reg_expression,
            'j3d': reg_j3d,
            'v3d': reg_v3d,
            'j2d': reg_j2d,
            'v2d': reg_v2d,
            'w2d': torch.tensor(two_d_weight, device=total_loss.device),
            'part_hand_j2d': reg_part_hand_j2d,
            'part_delta': reg_part_refine_delta,
            'part_hand_gate_mean': reg_part_refine_hand_gate,
            'w_part': torch.tensor(part_refine_weight, device=total_loss.device),
            'context_mamba_gate_mean': context_mamba_gate_mean,
        }

        return total_loss, dict_loss

    @staticmethod
    def add_specific_args(parent_parser):
        parser = ArgumentParser(parents=[parent_parser], add_help=False)
        # Detection
        parser.add_argument('--alpha_bce', type=float, default=10.0)
        parser.add_argument('--alpha_offset', type=float, default=1.0)

        # SMPL-X params
        parser.add_argument('--alpha_rotmat', type=float, default=0.1)
        parser.add_argument('--alpha_jaw_rotmat', type=float, default=0.0)
        parser.add_argument('--alpha_expression', type=float, default=0.0)
        parser.add_argument('--alpha_shape', type=float, default=1.0)
        parser.add_argument('--alpha_dist', type=float, default=1.0)
        parser.add_argument('--alpha_transl', type=float, default=1.0)

        # 3D
        parser.add_argument('--alpha_j3d', type=float, default=100.0)
        parser.add_argument('--alpha_v3d', type=float, default=100.0)

        # 2D
        parser.add_argument('--alpha_j2d', type=float, default=1.0)
        parser.add_argument('--alpha_v2d', type=float, default=1.0)
        parser.add_argument('--start_2d_epoch', type=int, default=10)
        parser.add_argument('--ramp_2d_epochs', type=int, default=5,
                            help='Number of epochs to linearly ramp 2D loss weights after start_2d_epoch')

        # HandAttn auxiliary losses.
        parser.add_argument('--alpha_part_refine_hand_j2d', type=float, default=0.0)
        parser.add_argument('--alpha_part_refine_delta', type=float, default=0.0)
        parser.add_argument('--alpha_part_refine_hand_gate', type=float, default=0.0)
        parser.add_argument('--part_refine_start_epoch', type=int, default=0)
        parser.add_argument(
            '--part_refine_ramp_epochs',
            type=int,
            default=1,
            help='Number of epochs to linearly ramp HandAttn auxiliary losses',
        )


    
        return parser

