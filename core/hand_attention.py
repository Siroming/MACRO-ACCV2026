# Copyright (c) 2026 Yiming Chen (MACRO contributions).
# See LICENSE.txt and NOTICE.txt for terms and third-party notices.

# MACRO contribution notes
# MACRO hand refinement: wrist-anchored token windows, local attention,
# and gated residual hand-pose updates on the shared mesh recovery model.

"""Wrist-anchored local hand attention refinement."""

from __future__ import annotations

from argparse import ArgumentParser

import torch
from torch import nn

from core.blocks import PartQueryDecoder, PartTokenWindowSampler
from core.model import Model as BaselineModel


class HandAttentionModel(BaselineModel):
    """Hand refinement with lightweight per-hand ROI attention."""

    def __init__(
        self,
        part_refine_hand_attn_window_size: int = 5,
        part_refine_hand_attn_depth: int = 1,
        part_refine_hand_attn_num_heads: int = 8,
        part_refine_hand_attn_hidden_dim: int = 512,
        part_refine_hand_attn_dropout: float = 0.0,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.part_refine_hand_attn_window_size = int(part_refine_hand_attn_window_size)
        self.part_refine_hand_attn_depth = int(part_refine_hand_attn_depth)
        self.part_refine_hand_attn_num_heads = int(part_refine_hand_attn_num_heads)
        self.part_refine_hand_attn_hidden_dim = int(part_refine_hand_attn_hidden_dim)
        self.part_refine_hand_attn_dropout = float(part_refine_hand_attn_dropout)

        self.hand_refine_window_sampler = None
        self.hand_refine_query_proj = None
        self.hand_refine_memory_proj = None
        self.hand_refine_decoder = None
        self.hand_refine_output_proj = None
        self.hand_refine_side_embedding = None

        if self._part_refine_active():
            refine_in_dim = self.embed_dim + self.camera_embed_dim
            if self.part_refine_hand_attn_hidden_dim % self.part_refine_hand_attn_num_heads != 0:
                raise ValueError(
                    "part_refine_hand_attn_hidden_dim must be divisible by part_refine_hand_attn_num_heads"
                )
            self.hand_refine_window_sampler = PartTokenWindowSampler(
                img_size=self.img_size,
                patch_size=self.patch_size,
                window_size=self.part_refine_hand_attn_window_size,
            )
            self.hand_refine_query_proj = nn.Linear(
                refine_in_dim,
                self.part_refine_hand_attn_hidden_dim,
            )
            self.hand_refine_memory_proj = nn.Linear(
                refine_in_dim,
                self.part_refine_hand_attn_hidden_dim,
            )
            self.hand_refine_decoder = PartQueryDecoder(
                dim=self.part_refine_hand_attn_hidden_dim,
                depth=self.part_refine_hand_attn_depth,
                num_heads=self.part_refine_hand_attn_num_heads,
                hidden_dim=self.part_refine_hand_attn_hidden_dim,
                dropout=self.part_refine_hand_attn_dropout,
            )
            self.hand_refine_output_proj = nn.Linear(
                self.part_refine_hand_attn_hidden_dim,
                refine_in_dim,
            )
            self.hand_refine_side_embedding = nn.Embedding(
                2, self.part_refine_hand_attn_hidden_dim
            )
            torch.nn.init.normal_(self.hand_refine_side_embedding.weight, std=0.02)


    def _refine_parts(
        self,
        z_all,
        z_central,
        batch_idx,
        coarse_j2d,
        rotvec,
        expression,
    ):
        if not self._part_refine_active() or rotvec.shape[0] == 0:
            return None

        feat_map = z_all[batch_idx]
        refined_rotvec = rotvec.clone()
        refined_expression = expression.clone()
        aux = {}

        if self.part_refine_hand and self.hand_refine_head is not None:
            left_xy = coarse_j2d[:, self.left_wrist_joint_idx, :2]
            right_xy = coarse_j2d[:, self.right_wrist_joint_idx, :2]
            if self.part_refine_detach_anchor:
                left_xy = left_xy.detach()
                right_xy = right_xy.detach()

            left_bank = self.hand_refine_window_sampler(feat_map, left_xy)
            right_bank = self.hand_refine_window_sampler(feat_map, right_xy)
            left_mem = self.hand_refine_memory_proj(left_bank)
            right_mem = self.hand_refine_memory_proj(right_bank)

            base_query = self.hand_refine_query_proj(z_central).unsqueeze(1)
            left_query = (
                base_query
                + self.hand_refine_side_embedding.weight[0].view(1, 1, -1)
            )
            right_query = (
                base_query
                + self.hand_refine_side_embedding.weight[1].view(1, 1, -1)
            )

            left_dec_out = self.hand_refine_decoder(
                left_query,
                left_mem,
                use_checkpoint=bool(self.training),
                need_weights=not self.training,
            )
            left_feat = self.hand_refine_output_proj(
                (left_dec_out[0] if isinstance(left_dec_out, tuple) else left_dec_out).squeeze(1)
            )
            right_dec_out = self.hand_refine_decoder(
                right_query,
                right_mem,
                use_checkpoint=bool(self.training),
                need_weights=not self.training,
            )
            right_feat = self.hand_refine_output_proj(
                (right_dec_out[0] if isinstance(right_dec_out, tuple) else right_dec_out).squeeze(1)
            )
            aux["part_refine_hand_attn_token_l2"] = 0.5 * (
                left_mem.norm(dim=-1).mean() + right_mem.norm(dim=-1).mean()
            )

            hand_input = torch.cat([z_central, left_feat, right_feat], dim=-1)
            hand_delta = self.hand_refine_head(hand_input).view(-1, 30, 3)
            hand_gate = None
            hand_gate_logit = None
            if (
                self.part_refine_hand_gate_enable
                and self.hand_refine_gate_head is not None
            ):
                hand_gate_logit = self.hand_refine_gate_head(hand_input).view(-1, 1, 1)
                hand_gate = torch.sigmoid(hand_gate_logit)
            refined_rotvec[:, 22:52] = (
                refined_rotvec[:, 22:52]
                + self.part_refine_residual_scale
                * (hand_delta if hand_gate is None else hand_gate * hand_delta)
            )
            aux["part_refine_hand_delta"] = hand_delta
            if hand_gate_logit is not None:
                aux["part_refine_hand_gate_logit"] = hand_gate_logit.view(-1)
                aux["part_refine_hand_gate"] = hand_gate.view(-1)
                aux["part_refine_hand_gate_mean"] = hand_gate.mean()


        return {
            "rotvec": refined_rotvec,
            "expression": refined_expression,
            **aux,
        }

    @staticmethod
    def add_specific_args(parent_parser):
        parser = ArgumentParser(parents=[parent_parser], add_help=False)
        parser.add_argument(
            "--part_refine_hand_attn_window_size",
            type=int,
            default=5,
            help="Window size for hand ROI token sampling (odd number recommended).",
        )
        parser.add_argument(
            "--part_refine_hand_attn_depth",
            type=int,
            default=1,
            help="Decoder depth for hand ROI attention refinement.",
        )
        parser.add_argument(
            "--part_refine_hand_attn_num_heads",
            type=int,
            default=8,
            help="Number of heads for hand ROI attention decoder.",
        )
        parser.add_argument(
            "--part_refine_hand_attn_hidden_dim",
            type=int,
            default=512,
            help="Hidden size for hand ROI attention decoder (must be divisible by heads).",
        )
        parser.add_argument(
            "--part_refine_hand_attn_dropout",
            type=float,
            default=0.0,
            help="Dropout for hand ROI attention decoder.",
        )
        return parser
