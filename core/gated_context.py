# Copyright (c) 2026 Yiming Chen (MACRO contributions).
# See LICENSE.txt and NOTICE.txt for terms and third-party notices.

# MACRO contribution notes
# MACRO entry-aware gating: combines image context, pooled person queries,
# and head/pelvis entry statistics to control the context residual.

"""Entry-aware gated context refinement for human queries."""

from argparse import ArgumentParser
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

from core.model import HPH
from core.context_mamba import ContextMambaEnhancer
from utils import pad_to_max


class GatedEntryContextMambaEnhancer(nn.Module):
    """Apply Context-Mamba only as much as a learned per-image gate allows."""

    def __init__(
        self,
        dim: int,
        num_entry_types: int = 2,
        num_layers: int = 1,
        d_state: int = 32,
        d_conv: int = 4,
        expand: int = 1,
        bidirectional: bool = True,
        dropout: float = 0.0,
        gate_hidden_dim: int = 256,
        gate_init_bias: float = -2.0,
        entry_aware: bool = True,
    ):
        super().__init__()
        self.entry_aware = bool(entry_aware)
        self.num_entry_types = int(num_entry_types)

        self.mamba = ContextMambaEnhancer(
            dim=dim,
            num_layers=num_layers,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            bidirectional=bidirectional,
            dropout=dropout,
        )

        gate_in_dim = dim * 2 + (self.num_entry_types if self.entry_aware else 0)
        self.gate = nn.Sequential(
            nn.LayerNorm(gate_in_dim),
            nn.Linear(gate_in_dim, int(gate_hidden_dim)),
            nn.GELU(),
            nn.Linear(int(gate_hidden_dim), 1),
        )
        with torch.no_grad():
            self.gate[-1].bias.fill_(float(gate_init_bias))

    def _entry_histogram(
        self,
        entry_type_grouped: Optional[torch.Tensor],
        mask: Optional[torch.Tensor],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if not self.entry_aware:
            return torch.zeros((batch_size, 0), device=device, dtype=dtype)
        if entry_type_grouped is None or mask is None:
            return torch.zeros((batch_size, self.num_entry_types), device=device, dtype=dtype)

        entry_type_grouped = entry_type_grouped.clamp(0, self.num_entry_types - 1)
        onehot = F.one_hot(entry_type_grouped, num_classes=self.num_entry_types).to(dtype)
        valid = mask.to(dtype).unsqueeze(-1)
        hist = (onehot * valid).sum(dim=1)
        denom = valid.sum(dim=1).clamp_min(1.0)
        return hist / denom

    def forward(
        self,
        context: torch.Tensor,
        x_central: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        entry_type_grouped: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        enhanced = self.mamba(context)

        if mask is None:
            person_pool = x_central.mean(dim=1)
        else:
            valid = mask.to(x_central.dtype).unsqueeze(-1)
            person_pool = (x_central * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)

        context_pool = context.mean(dim=1)
        entry_hist = self._entry_histogram(
            entry_type_grouped=entry_type_grouped,
            mask=mask,
            batch_size=context.shape[0],
            device=context.device,
            dtype=context.dtype,
        )
        gate_input = torch.cat([context_pool, person_pool, entry_hist], dim=-1)
        gate = torch.sigmoid(self.gate(gate_input)).view(-1, 1, 1)

        # Gated residual keeps early training close to the baseline context.
        out = context + gate * (enhanced - context)
        return out, gate.flatten()


class HPHGatedEntryContextMamba(HPH):
    """HPH variant with gated entry-aware Context-Mamba before cross-attention."""

    def __init__(
        self,
        *args,
        context_mamba_layers: int = 1,
        context_mamba_d_state: int = 32,
        context_mamba_d_conv: int = 4,
        context_mamba_expand: int = 1,
        context_mamba_bidirectional: int = 1,
        context_mamba_dropout: float = 0.0,
        context_mamba_gate_hidden_dim: int = 256,
        context_mamba_gate_init_bias: float = -2.0,
        context_mamba_entry_aware: int = 1,
        num_entry_types: int = 2,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        context_dim = int(self.cross_queries_x.shape[-1])
        self.context_enhancer = GatedEntryContextMambaEnhancer(
            dim=context_dim,
            num_entry_types=num_entry_types,
            num_layers=context_mamba_layers,
            d_state=context_mamba_d_state,
            d_conv=context_mamba_d_conv,
            expand=context_mamba_expand,
            bidirectional=bool(context_mamba_bidirectional),
            dropout=context_mamba_dropout,
            gate_hidden_dim=context_mamba_gate_hidden_dim,
            gate_init_bias=context_mamba_gate_init_bias,
            entry_aware=bool(context_mamba_entry_aware),
        )
        self.last_context_mamba_gate = None

    def _group_entry_types(self, idx_det, counts):
        if idx_det is None or len(idx_det) <= 3 or counts is None:
            return None
        entry_type = idx_det[3].long()
        grouped, _ = pad_to_max(entry_type[:, None], counts)
        return grouped.squeeze(-1).long()

    def cross_attn_inputs(self, x, x_central, idx_0, idx_det):
        x, x_central, mask, num_ppl, counts = super().cross_attn_inputs(
            x, x_central, idx_0, idx_det
        )
        entry_type_grouped = self._group_entry_types(idx_det, counts)
        x, gate = self.context_enhancer(
            context=x,
            x_central=x_central,
            mask=mask,
            entry_type_grouped=entry_type_grouped,
        )
        self.last_context_mamba_gate = gate
        return x, x_central, mask, num_ppl, counts





