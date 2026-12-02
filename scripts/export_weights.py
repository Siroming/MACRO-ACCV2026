# Copyright (c) 2026 Yiming Chen (MACRO contributions).
# See LICENSE.txt and NOTICE.txt for terms and third-party notices.

"""Export MACRO inference weights from a local training checkpoint."""

import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')

import torch
import yaml

from scripts.checkpoints import merge_model_config, release_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    source = Path(args.checkpoint).resolve()
    output = Path(args.output).resolve()
    if not source.is_file():
        parser.error('Supply an existing local training checkpoint.')
    if source == output or output.exists():
        parser.error('Output must be a new file separate from the training checkpoint.')
    with open(args.config, encoding='utf-8') as stream:
        configuration = yaml.safe_load(stream) or {}
    checkpoint = torch.load(source, map_location='cpu', weights_only=False)
    settings = merge_model_config(checkpoint, configuration)
    from core.macro import MACRO
    model = MACRO(**settings, pretrained_backbone=False)
    exported = release_checkpoint(model, checkpoint, settings)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as stream:
        torch.save(exported, stream)
    print(f'Saved MACRO inference weights to {output}')


if __name__ == '__main__':
    main()
