# Copyright (c) 2026 Yiming Chen (MACRO contributions).
# See LICENSE.txt and NOTICE.txt for terms and third-party notices.

# MACRO contribution notes
# MACRO integration: combines multi-anchor person queries, entry-aware
# gated context Mamba, and wrist-anchored hand refinement.

"""MACRO: multi-anchor detection, gated context, and local hand refinement."""

from argparse import ArgumentParser
from core.hand_attention import HandAttentionModel


class MACRO(HandAttentionModel):
    """Whole-body mesh recovery model with entry-aware gated Context-Mamba HPH."""

    def __init__(
        self,
        context_mamba_enable: int = 1,
        context_mamba_layers: int = 1,
        context_mamba_d_state: int = 32,
        context_mamba_d_conv: int = 4,
        context_mamba_expand: int = 1,
        context_mamba_bidirectional: int = 1,
        context_mamba_dropout: float = 0.0,
        context_mamba_gate_hidden_dim: int = 256,
        context_mamba_gate_init_bias: float = -2.0,
        context_mamba_entry_aware: int = 1,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.context_mamba_enable = bool(context_mamba_enable)
        if not self.context_mamba_enable:
            return
        from core.gated_context import HPHGatedEntryContextMamba

        self.x_attention_head = HPHGatedEntryContextMamba(
            num_body_joints=self.nrot - 1,
            context_dim=self.embed_dim + self.camera_embed_dim,
            dim=1024,
            depth=self.xat_depth,
            heads=self.xat_num_heads,
            mlp_dim=1024,
            dim_head=32,
            dropout=0.0,
            emb_dropout=0.0,
            at_token_res=self.img_size // self.patch_size,
            num_betas=self.num_betas,
            context_mamba_layers=context_mamba_layers,
            context_mamba_d_state=context_mamba_d_state,
            context_mamba_d_conv=context_mamba_d_conv,
            context_mamba_expand=context_mamba_expand,
            context_mamba_bidirectional=context_mamba_bidirectional,
            context_mamba_dropout=context_mamba_dropout,
            context_mamba_gate_hidden_dim=context_mamba_gate_hidden_dim,
            context_mamba_gate_init_bias=context_mamba_gate_init_bias,
            context_mamba_entry_aware=context_mamba_entry_aware,
            num_entry_types=self.num_entry_types,
        )

    def forward(self, *args, **kwargs):
        out = super().forward(*args, **kwargs)
        is_training = bool(kwargs.get("is_training", False))
        gate = getattr(self.x_attention_head, "last_context_mamba_gate", None)
        if is_training and isinstance(out, dict):
            if gate is None:
                out["context_mamba_gate_mean"] = out["rotvec"].new_tensor(0.0)
            else:
                out["context_mamba_gate_mean"] = gate.mean()
        return out

    @staticmethod
    def add_specific_args(parent_parser):
        parser = ArgumentParser(parents=[parent_parser], add_help=False)
        parser.add_argument(
            "--context_mamba_enable", type=int, default=1, choices=[0, 1],
            help="Enable entry-aware gated Context Mamba.",
        )
        parser.add_argument("--context_mamba_layers", type=int, default=1)
        parser.add_argument("--context_mamba_d_state", type=int, default=32)
        parser.add_argument("--context_mamba_d_conv", type=int, default=4)
        parser.add_argument("--context_mamba_expand", type=int, default=1)
        parser.add_argument("--context_mamba_bidirectional", type=int, default=1, choices=[0, 1])
        parser.add_argument("--context_mamba_dropout", type=float, default=0.0)
        parser.add_argument("--context_mamba_gate_hidden_dim", type=int, default=256)
        parser.add_argument("--context_mamba_gate_init_bias", type=float, default=-2.0)
        parser.add_argument("--context_mamba_entry_aware", type=int, default=1, choices=[0, 1])
        return HandAttentionModel.add_specific_args(parser)


Model = MACRO
