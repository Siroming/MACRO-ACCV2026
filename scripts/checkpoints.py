# Copyright (c) 2026 Yiming Chen (MACRO contributions).
# See LICENSE.txt and NOTICE.txt for terms and third-party notices.

"""Model configuration, training restoration, and inference-weight export."""

from argparse import Namespace
from collections.abc import Mapping
import math

import torch
from torch.nn.parallel import DataParallel, DistributedDataParallel


MODEL_DEFAULTS = {
    'backbone': 'dinov2_vitb14',
    'img_size': 896,
    'body_model': 'smplx',
    'num_betas': 10,
    'camera_embedding': 'geometric',
    'camera_embedding_num_bands': 16,
    'camera_embedding_max_resolution': 64,
    'nearness': True,
    'clip_dist': True,
    'xat_depth': 2,
    'xat_num_heads': 8,
    'person_center': 'head',
    'multi_entry_detection': False,
    'part_refine_enable': False,
    'part_refine_hand': False,
    'part_refine_hidden_dim': 1024,
    'part_refine_dropout': 0.0,
    'part_refine_residual_scale': 0.05,
    'part_refine_detach_anchor': True,
    'part_refine_hand_gate_enable': False,
    'part_refine_hand_gate_init_bias': -2.0,
    'part_refine_hand_attn_window_size': 5,
    'part_refine_hand_attn_depth': 1,
    'part_refine_hand_attn_num_heads': 8,
    'part_refine_hand_attn_hidden_dim': 512,
    'part_refine_hand_attn_dropout': 0.0,
    'context_mamba_enable': True,
    'context_mamba_layers': 1,
    'context_mamba_d_state': 32,
    'context_mamba_d_conv': 4,
    'context_mamba_expand': 1,
    'context_mamba_bidirectional': True,
    'context_mamba_dropout': 0.0,
    'context_mamba_gate_hidden_dim': 256,
    'context_mamba_gate_init_bias': -2.0,
    'context_mamba_entry_aware': True,
}
STRING_CHOICES = {
    'backbone': {'dinov2_vits14', 'dinov2_vitb14', 'dinov2_vitl14', 'dinov2_vitg14'},
    'body_model': {'smpl', 'smplx'},
    'camera_embedding': {'geometric', None},
    'person_center': {'head', 'pelvis', 'nose', None},
}
EXTERNAL_PREFIX = 'smpl_layer.'
RELEASE_FORMAT = 'macro-inference-v1'


def argument_dict(value):
    """Copy a configuration mapping or argparse namespace."""
    if value is None:
        return {}
    if isinstance(value, Namespace):
        return vars(value).copy()
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError('Model arguments must be a mapping or argparse namespace.')


def model_config(arguments, include_defaults=True):
    """Select and validate the scalar MACRO model configuration."""
    source = argument_dict(arguments)
    result = dict(MODEL_DEFAULTS) if include_defaults else {}
    for key, default in MODEL_DEFAULTS.items():
        if key not in source:
            continue
        value = source[key]
        if isinstance(value, (list, tuple)):
            if len(value) != 1:
                raise ValueError(f'Model field {key} requires one value.')
            value = value[0]
        if key == 'num_betas' and value is None:
            value = default
        if key in STRING_CHOICES:
            if value not in STRING_CHOICES[key]:
                raise ValueError(f'Unsupported model field {key}.')
        elif isinstance(default, bool):
            if not isinstance(value, (bool, int)) or value not in (0, 1):
                raise ValueError(f'Model field {key} requires a boolean value.')
            value = bool(value)
        elif isinstance(default, int):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f'Model field {key} requires a positive integer.')
        else:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f'Model field {key} requires a finite number.')
            value = float(value)
        result[key] = value
    return result


def checkpoint_config(checkpoint):
    """Read model fields from an inference package or training checkpoint."""
    if not isinstance(checkpoint, Mapping):
        raise TypeError('Checkpoint must be a mapping.')
    if 'model_config' in checkpoint:
        if checkpoint.get('format') != RELEASE_FORMAT:
            raise ValueError('Unsupported inference checkpoint format.')
        return model_config(checkpoint['model_config'])
    return model_config(checkpoint.get('args'), include_defaults=False)


def merge_model_config(checkpoint, configuration):
    """Combine matching checkpoint and supplied model settings."""
    stored = checkpoint_config(checkpoint)
    supplied = model_config(configuration, include_defaults=False)
    conflicts = [key for key in stored.keys() & supplied.keys() if stored[key] != supplied[key]]
    if conflicts:
        raise ValueError('Checkpoint/configuration mismatch: ' + ', '.join(sorted(conflicts)))
    return model_config({**stored, **supplied})


def validate_checkpoint_config(checkpoint, arguments):
    """Check checkpoint model settings against the selected runtime settings."""
    stored = checkpoint_config(checkpoint)
    selected = model_config(arguments)
    conflicts = [key for key in stored if stored[key] != selected[key]]
    if conflicts:
        raise ValueError('Checkpoint/configuration mismatch: ' + ', '.join(sorted(conflicts)))


def finetune_state_options(checkpoint, arguments, state):
    """Validate stage changes and identify newly introduced model tensors."""
    stored = checkpoint_config(checkpoint)
    selected = model_config(arguments)
    source_hand = bool(stored.get('part_refine_enable', any(
        key.startswith('hand_refine_') for key in state
    ))) and bool(stored.get('part_refine_hand', True))
    source_context = bool(stored.get('context_mamba_enable',
        'context_mamba_layers' in stored or any(
            key.startswith('x_attention_head.context_enhancer.') for key in state
        )
    ))
    target_hand = selected['part_refine_enable'] and selected['part_refine_hand']
    target_context = selected['context_mamba_enable']
    source_multi_entry = bool(stored.get('multi_entry_detection', any(
        key.startswith('entry_type_embedding.') for key in state
    )))
    if (source_hand and not target_hand) or (source_context and not target_context):
        raise ValueError('Fine-tuning cannot remove an active model component.')

    allowed_changes = {'img_size'}
    if not source_hand:
        allowed_changes.update(key for key in MODEL_DEFAULTS if key.startswith('part_refine_'))
    if not source_context:
        allowed_changes.update(key for key in MODEL_DEFAULTS if key.startswith('context_mamba_'))
    if not source_multi_entry:
        allowed_changes.add('multi_entry_detection')
    conflicts = [key for key in stored if key not in allowed_changes and stored[key] != selected[key]]
    if conflicts:
        raise ValueError('Checkpoint/configuration mismatch: ' + ', '.join(sorted(conflicts)))

    prefixes = []
    if selected['multi_entry_detection'] and not source_multi_entry:
        prefixes.append('entry_type_embedding.')
    if target_hand and not source_hand:
        prefixes.append('hand_refine_')
    if target_context and not source_context:
        prefixes.append('x_attention_head.context_enhancer.')
    return tuple(prefixes)


def unwrap_model(model):
    """Access the model inside a data-parallel wrapper."""
    if isinstance(model, (DataParallel, DistributedDataParallel)):
        return model.module
    return model


def normalized_state_dict(state):
    """Remove one data-parallel prefix and validate tensor entries."""
    if not isinstance(state, Mapping):
        raise TypeError('Model state must be a mapping.')
    result = {}
    for key, value in state.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise TypeError('Model state entries must have string keys and tensor values.')
        normalized = key.removeprefix('module.')
        if normalized in result:
            raise ValueError(f'Duplicate model state key: {normalized}')
        result[normalized] = value
    return result


def checkpoint_state(checkpoint):
    """Read tensors from a packaged checkpoint or tensor-only state dictionary."""
    if not isinstance(checkpoint, Mapping):
        raise TypeError('Checkpoint must be a mapping.')
    return normalized_state_dict(checkpoint.get('model_state_dict', checkpoint))


def load_model_state(model, state, allowed_missing_prefixes=(), allowed_missing_keys=()):
    """Restore model state with explicit allowances for new stage tensors."""
    target = unwrap_model(model)
    incoming = normalized_state_dict(state)
    expected = target.state_dict()
    missing = [key for key in expected if key not in incoming
               and not key.startswith((EXTERNAL_PREFIX, *allowed_missing_prefixes))
               and key not in allowed_missing_keys]
    unexpected = [key for key in incoming if key not in expected]
    mismatched = [key for key in incoming.keys() & expected.keys()
                  if incoming[key].shape != expected[key].shape]
    if missing or unexpected or mismatched:
        details = []
        for label, keys in [('missing', missing), ('unexpected', unexpected), ('shape mismatch', mismatched)]:
            if keys:
                details.append(label + ': ' + ', '.join(sorted(keys)))
        raise RuntimeError('Invalid model state; ' + '; '.join(details))
    return target.load_state_dict(incoming, strict=False)


def release_checkpoint(model, checkpoint, configuration):
    """Build an inference package with core tensors and validated model settings."""
    settings = merge_model_config(checkpoint, configuration)
    target = unwrap_model(model)
    expected = target.state_dict()
    incoming = checkpoint_state(checkpoint)
    for key in incoming.keys() & expected.keys():
        if key.startswith(EXTERNAL_PREFIX) and not torch.equal(
            incoming[key].detach().cpu(), expected[key].detach().cpu()
        ):
            raise ValueError('SMPL state differs from the supplied external model assets.')
    public_state = {
        key: value.detach().cpu().clone()
        for key, value in incoming.items()
        if key in expected and not key.startswith(EXTERNAL_PREFIX)
    }
    if any(value.is_floating_point() and not torch.isfinite(value).all() for value in public_state.values()):
        raise ValueError('Model parameters must be finite.')
    load_model_state(target, public_state)
    return {
        'format': RELEASE_FORMAT,
        'model_config': settings,
        'model_state_dict': public_state,
    }
