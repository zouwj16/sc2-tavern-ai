"""Check installed dependencies, the CUDA toolchain and the optional local rule bundle."""
import argparse
from importlib import metadata
import os
from pathlib import Path
import shutil
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sc2shop.paths import resolve_data_root, missing_runtime_data, require_runtime_data

REQUIRED = ('numpy', 'torch', 'psutil', 'tensorboard')


def version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-data', action='store_true',
                        help='fail unless the local rule bundle (sc2shop/rules) is available')
    args = parser.parse_args()
    missing = []
    for name in REQUIRED:
        found = version(name)
        print(f'{name}: {found or "MISSING"}')
        if found is None: missing.append(name)
    try:
        import torch
        print('CUDA (torch): '+(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'not available'))
    except ImportError:
        pass
    nvcc = os.environ.get('SC2_NVCC', '/usr/local/cuda/bin/nvcc')
    print('nvcc: '+(nvcc if Path(nvcc).exists() or shutil.which(nvcc) else 'not found (set SC2_NVCC; needed for GPU training)'))
    print('Rule bundle (sc2shop/rules): '+('missing - optional, see docs/RULE_DATA.md' if missing_runtime_data() else 'available'))
    print('Data root: '+str(resolve_data_root()))
    if args.require_data:
        require_runtime_data()
    if missing:
        print('Install the missing packages: python -m pip install -r requirements.txt', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
