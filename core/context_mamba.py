# Copyright (c) 2026 Yiming Chen (MACRO contributions).
# See LICENSE.txt and NOTICE.txt for terms and third-party notices.

# MACRO contribution notes
# MACRO context adapter: bidirectional context-token processing and fusion.
# The underlying Mamba operator is supplied by the mamba-ssm dependency.

"""Bidirectional context-token Mamba adapter."""
import torch
from torch import nn
from mamba_ssm import Mamba


class ContextMambaEnhancer(nn.Module):
    """Enhance context tokens with (bi-directional) Mamba before cross-attention."""

    def __init__(
        self,
        dim: int,
        num_layers: int = 1,
        d_state: int = 64,
        d_conv: int = 4,
        expand: int = 2,
        bidirectional: bool = True,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_layers = max(1, int(num_layers))
        
        self.bidirectional = bool(bidirectional)
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(self.num_layers)])
        self.dropouts = nn.ModuleList([nn.Dropout(dropout) for _ in range(self.num_layers)])
        self.forward_mixers = nn.ModuleList(
            [self._build_mixer(dim, d_state, d_conv, expand) for _ in range(self.num_layers)]
        )
        if self.bidirectional:
            self.backward_mixers = nn.ModuleList(
                [self._build_mixer(dim, d_state, d_conv, expand) for _ in range(self.num_layers)]
            )
            self.fusions = nn.ModuleList([nn.Linear(dim * 2, dim) for _ in range(self.num_layers)])
        else:
            self.backward_mixers = None
            self.fusions = None

    @staticmethod
    def _build_mixer(dim: int, d_state: int, d_conv: int, expand: int) -> nn.Module:
        return Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        out = context
        for idx in range(self.num_layers):
            residual = out
            x = self.norms[idx](out)
            y_fwd = self.forward_mixers[idx](x)
            if self.bidirectional:
                y_bwd = self.backward_mixers[idx](torch.flip(x, dims=[1]))
                y_bwd = torch.flip(y_bwd, dims=[1])
                y = self.fusions[idx](torch.cat([y_fwd, y_bwd], dim=-1))
            else:
                y = y_fwd
            out = residual + self.dropouts[idx](y)
        return out
