# Copyright (c) 2026 Yiming Chen (MACRO contributions).
# See LICENSE.txt and NOTICE.txt for terms and third-party notices.

"""Validate the documented Linux environment and Mamba CUDA execution."""
import argparse
import importlib
from importlib.metadata import version, PackageNotFoundError
import os
from pathlib import Path
import platform
import sys


def check_package_versions(root):
    """Validate installed distributions against the project requirements."""
    failures = []
    try:
        from packaging.requirements import Requirement
    except ImportError:
        return ['packaging: install the base dependencies from requirements.txt.']
    checked = set()
    for filename in ('requirements.txt', 'requirements-mamba.txt'):
        for line in (root / filename).read_text(encoding='utf-8').splitlines():
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            requirement = Requirement(line)
            if requirement.marker and not requirement.marker.evaluate():
                continue
            try:
                installed = version(requirement.name)
            except PackageNotFoundError:
                failures.append(f'{requirement.name}: not installed')
                continue
            if requirement.name.lower() not in checked:
                print(f'{requirement.name}: {installed}')
                checked.add(requirement.name.lower())
            if requirement.specifier and not requirement.specifier.contains(installed, prereleases=True):
                failures.append(f'{requirement.name}: requires {requirement.specifier}, found {installed}')
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
    os.environ.setdefault('XFORMERS_DISABLED', '1')
    print(f'Python: {sys.version.split()[0]}')
    failures = check_package_versions(root)
    if platform.system() != 'Linux':
        failures.append('Platform: the documented installation uses Linux.')
    if sys.version_info[:2] != (3, 9):
        failures.append('Python: the documented installation uses Python 3.9.')
    if failures:
        print('\nFAILED\n' + '\n'.join(failures))
        return 1
    for module in ('torch', 'numpy', 'scipy', 'PIL', 'yaml', 'einops', 'roma',
                   'smplx', 'chumpy', 'pandas', 'cv2', 'pyrender', 'trimesh',
                   'plyfile', 'torch.utils.tensorboard', 'transformers', 'triton', 'mamba_ssm',
                   'selective_scan_cuda', 'causal_conv1d_cuda'):
        try:
            importlib.import_module(module)
        except Exception as exc:
            failures.append(f'{module}: {type(exc).__name__}: {exc}')

    dino_root = Path(os.environ.get('DINOV2_REPO', root / 'vendor/dinov2_repo'))
    if not (dino_root / 'dinov2/models/vision_transformer.py').is_file():
        failures.append('DINOv2 source missing: set DINOV2_REPO to a complete checkout.')
    else:
        sys.path.insert(0, str(dino_root))
        try:
            importlib.import_module('dinov2.models.vision_transformer')
        except Exception as exc:
            failures.append(f'DINOv2 import: {type(exc).__name__}: {exc}')

    if failures:
        print('\nFAILED\n' + '\n'.join(failures))
        return 1

    import torch
    from mamba_ssm import Mamba
    print(f'PyTorch CUDA runtime: {torch.version.cuda}')
    if torch.version.cuda != '11.8':
        print('FAILED: the documented installation uses the PyTorch CUDA 11.8 runtime.')
        return 1
    if not torch.cuda.is_available():
        print('FAILED: CUDA GPU unavailable; Mamba GPU check cannot run.')
        return 1
    try:
        model = Mamba(d_model=32, d_state=16, d_conv=4, expand=1).cuda()
        x = torch.randn(2, 32, 32, device='cuda', requires_grad=True)
        y = model(x)
        y.square().mean().backward()
        torch.cuda.synchronize()
        if y.shape != x.shape or not torch.isfinite(y).all() or x.grad is None or not torch.isfinite(x.grad).all():
            raise RuntimeError('Invalid Mamba outputs or gradients')
        importlib.import_module('core.macro')
        importlib.import_module('scripts.engine')
    except Exception as exc:
        print(f'FAILED: CUDA/framework check: {type(exc).__name__}: {exc}')
        return 1
    print('PASS: environment versions, runtime imports, Mamba CUDA forward/backward, and framework imports.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
