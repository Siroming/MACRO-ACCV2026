# Copyright (c) 2026 Yiming Chen (MACRO contributions).
# See LICENSE.txt and NOTICE.txt for terms and third-party notices.

"""Run MACRO on one image using a user-supplied full checkpoint."""
import argparse
import os
from pathlib import Path
import sys

os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from scripts.inference import load_model, open_image, get_camera_parameters


def to_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: to_cpu(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [to_cpu(item) for item in value]
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', default='outputs/prediction.pt')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--fov', type=float, default=60.0)
    parser.add_argument('--det-thresh', type=float, default=0.5)
    args = parser.parse_args()
    device = torch.device(args.device)
    model, _ = load_model(ckpt_path=args.checkpoint, config_path=args.config, device=device)
    x, _ = open_image(args.image, model.img_size, device=device)
    camera = get_camera_parameters(model.img_size, fov=args.fov, device=device)
    with torch.inference_mode():
        predictions = model(x, K=camera, is_training=False, det_thresh=args.det_thresh, nms_kernel_size=3)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(to_cpu(predictions), output)
    print(f'Saved predictions to {output}')


if __name__ == '__main__':
    main()
