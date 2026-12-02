# Copyright (c) 2026 Yiming Chen (MACRO contributions).
# See LICENSE.txt and NOTICE.txt for terms and third-party notices.

# MACRO contribution notes
# MACRO hand-pose residual prediction head.
# Existing upstream attribution and license notices are retained below.

# Multi-HMR
# Copyright (c) 2024-present NAVER Corp.
# CC BY-NC-SA 4.0 license

import torch
from torch import nn


class PartRefineMLP(nn.Module):
    """Small residual head used by HandAttn residual prediction."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.0):
        super().__init__()
        hidden_dim = int(max(32, hidden_dim))
        self.net = nn.Sequential(
            nn.Linear(int(in_dim), hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, int(out_dim)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
