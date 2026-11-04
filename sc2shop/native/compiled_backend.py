"""Fail closed when a native runtime has incompatible or changed binaries.

scripts/build_native.py writes the binaries and native/data/native_backend.json.
Without either, the same modules run as plain Python with identical results.
"""
import hashlib
import importlib
import json
from pathlib import Path
import sys
import sysconfig


def verify_native_backend(root):
    root = Path(root).resolve()
    path = root/'native/data/native_backend.json'
    if not path.exists():
        if any((root/'native').glob('*.so')) or any((root/'native').glob('*.pyd')):
            raise RuntimeError('Native extensions without native_backend.json; rebuild them')
        return None
    manifest = json.loads(path.read_text('utf8'))
    if manifest['cache_tag'] != sys.implementation.cache_tag or manifest['soabi'] != sysconfig.get_config_var('SOABI'):
        raise RuntimeError('Native backend Python ABI mismatch')
    for name, record in manifest['modules'].items():
        binary = (root/record['binary']).resolve()
        if not binary.is_relative_to(root/'native'):
            raise RuntimeError('Native backend path escapes package')
        module = importlib.import_module('sc2shop.native.'+name)
        if Path(module.__file__).resolve() != binary:
            raise RuntimeError('Required native extension not loaded: '+name)
        if hashlib.sha256(binary.read_bytes()).hexdigest() != record['sha256']:
            raise RuntimeError('Native extension changed: '+name)
        if hashlib.sha256((root/'native'/f'{name}.py').read_bytes()).hexdigest() != record['source_sha256']:
            raise RuntimeError('Native source/binary mismatch: '+name)
    return manifest
