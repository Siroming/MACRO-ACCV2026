# Copyright (c) 2026 Yiming Chen (MACRO contributions).
# See LICENSE.txt and NOTICE.txt for terms and third-party notices.

# MACRO contribution notes
# MACRO local hand-attention components: anchor-centered token-window
# sampling and query-to-window attention used by the hand refinement branch.
# Existing upstream attribution and license notices are retained below.

# Multi-HMR
# Copyright (c) 2024-present NAVER Corp.
# CC BY-NC-SA 4.0 license

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class PartTokenWindowSampler(nn.Module):
    """Sample a fixed local token window around image-space anchors.

    Returns a token bank per anchor in `[N, window_size * window_size, C]`.
    Sampling uses bilinear interpolation over the dense token map and clamps
    out-of-bound anchors to the valid image range.
    """

    def __init__(self, img_size: int, patch_size: int, window_size: int = 5, align_corners: bool = True):
        super().__init__()
        self.img_size = int(img_size)
        self.patch_size = int(patch_size)
        self.window_size = int(window_size)
        self.align_corners = bool(align_corners)
        if self.window_size <= 0 or self.window_size % 2 == 0:
            raise ValueError(f"window_size must be positive odd, got {window_size}")

        radius = self.window_size // 2
        offsets = torch.arange(-radius, radius + 1, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(offsets, offsets, indexing="ij")
        self.register_buffer("offset_grid", torch.stack([grid_x, grid_y], dim=-1), persistent=False)

    def forward(self, feat_map: torch.Tensor, points_xy: torch.Tensor) -> torch.Tensor:
        if feat_map.ndim != 4:
            raise ValueError(f"feat_map must be [N,C,H,W], got {tuple(feat_map.shape)}")
        if points_xy.ndim != 2 or points_xy.shape[-1] != 2:
            raise ValueError(f"points_xy must be [N,2], got {tuple(points_xy.shape)}")
        if feat_map.shape[0] != points_xy.shape[0]:
            raise ValueError(f"feat_map/person mismatch: {feat_map.shape[0]} vs {points_xy.shape[0]}")
        if feat_map.shape[0] == 0:
            return feat_map.new_zeros((0, self.window_size * self.window_size, feat_map.shape[1]))

        n, _, h, w = feat_map.shape
        points_xy = torch.nan_to_num(
            points_xy,
            nan=0.0,
            posinf=float(self.img_size - 1),
            neginf=0.0,
        )
        px = points_xy[:, 0].clamp(0.0, float(self.img_size - 1))
        py = points_xy[:, 1].clamp(0.0, float(self.img_size - 1))

        fx = px / float(self.patch_size) - 0.5
        fy = py / float(self.patch_size) - 0.5
        base = torch.stack([fx, fy], dim=-1).view(n, 1, 1, 2)
        sample_grid = base + self.offset_grid.view(1, self.window_size, self.window_size, 2)

        gx = sample_grid[..., 0]
        gy = sample_grid[..., 1]
        if w <= 1:
            gx = torch.zeros_like(gx)
        else:
            gx = 2.0 * (gx / float(w - 1)) - 1.0
        if h <= 1:
            gy = torch.zeros_like(gy)
        else:
            gy = 2.0 * (gy / float(h - 1)) - 1.0
        grid = torch.stack([gx, gy], dim=-1)

        sampled = F.grid_sample(
            feat_map,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=self.align_corners,
        )
        sampled = sampled.permute(0, 2, 3, 1).reshape(n, self.window_size * self.window_size, feat_map.shape[1])
        return sampled


class PartQueryDecoderBlock(nn.Module):
    """Small decoder block: self-attn -> cross-attn -> FFN."""

    def __init__(self, dim: int, num_heads: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.self_norm = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.cross_norm = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries: torch.Tensor, memory: torch.Tensor, need_weights: bool = False):
        q = self.self_norm(queries)
        self_out, _ = self.self_attn(q, q, q, need_weights=False)
        queries = queries + self.dropout(self_out)

        q = self.cross_norm(queries)
        cross_out, attn_weights = self.cross_attn(q, memory, memory, need_weights=need_weights)
        queries = queries + self.dropout(cross_out)

        q = self.ffn_norm(queries)
        queries = queries + self.dropout(self.ffn(q))
        if need_weights:
            return queries, attn_weights
        return queries


class PartQueryDecoder(nn.Module):
    """Stack of part-query decoder blocks."""

    def __init__(self, dim: int, depth: int = 2, num_heads: int = 8, hidden_dim: int = 1024, dropout: float = 0.0):
        super().__init__()
        depth = max(1, int(depth))
        self.layers = nn.ModuleList(
            [
                PartQueryDecoderBlock(
                    dim=dim,
                    num_heads=num_heads,
                    hidden_dim=hidden_dim,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )
        self.final_norm = nn.LayerNorm(dim)

    def forward(
        self,
        queries: torch.Tensor,
        memory: torch.Tensor,
        use_checkpoint: bool = False,
        need_weights: bool = False,
    ):
        out = queries
        all_attn = [] if need_weights else None
        for layer in self.layers:
            if use_checkpoint and out.requires_grad:
                if need_weights:
                    out, attn = checkpoint(layer, out, memory, True, use_reentrant=False)
                    all_attn.append(attn)
                else:
                    out = checkpoint(layer, out, memory, use_reentrant=False)
            else:
                if need_weights:
                    out, attn = layer(out, memory, need_weights=True)
                    all_attn.append(attn)
                else:
                    out = layer(out, memory)
        if need_weights:
            return self.final_norm(out), all_attn
        return self.final_norm(out)


