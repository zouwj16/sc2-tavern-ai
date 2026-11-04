"""Optional, privately installed game art and labels; no assets are distributed."""
import json
import os
from pathlib import Path


def directory():
    configured = os.environ.get('SC2_ASSET_ROOT')
    return Path(configured).expanduser().resolve() if configured else None


def units():
    root = directory()
    if root is None or not (root/'unit_manifest.json').is_file():
        return {}
    return json.loads((root/'unit_manifest.json').read_text('utf8'))['units']


def file(name):
    root = directory()
    if root is None:
        raise FileNotFoundError('No local display assets configured')
    path = (root/name).resolve()
    if root not in path.parents:
        raise FileNotFoundError(name)
    return path
