"""Select an immutable runtime without depending on offline data tooling."""
import hashlib
import json
import os
from pathlib import Path
import sys


def select_runtime(path):
    path=Path(path).resolve()
    if any(k=='sc2shop' or k.startswith('sc2shop.') for k in sys.modules):
        raise ValueError('Select frozen runtime before importing sc2shop')
    seal=json.loads((path/'RUNTIME.json').read_text('utf8'))
    for relative,digest in seal['files'].items():
        entry=(path/relative).resolve()
        if path not in entry.parents:raise ValueError('Runtime inventory escapes root')
        expected=digest.get('sha256') if isinstance(digest,dict) else digest
        actual=hashlib.sha256()
        with entry.open('rb') as stream:
            for chunk in iter(lambda:stream.read(1024*1024),b''):actual.update(chunk)
        if actual.hexdigest()!=expected:raise ValueError('Runtime changed: '+relative)
    sys.path.insert(0,str(path))
    os.environ['SC2SHOP_DATA_ROOT']=str(path/'sc2shop/rules')
    if seal.get('kind')=='cuda-jax-ppo':return seal
    from sc2shop.rl.config import code_hash
    from sc2shop.native.compiled_backend import verify_native_backend
    verify_native_backend(path/'sc2shop')
    if code_hash()!=seal['code_hash']:raise ValueError('Runtime implementation mismatch')
    return seal
