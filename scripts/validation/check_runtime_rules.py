"""Verify the committed rule bundle against its file and catalog fingerprints."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sc2shop.paths import require_runtime_data
from sc2shop.catalog import Catalog


def verify(root=None):
    root = require_runtime_data(root)
    manifest = json.loads((root/'MANIFEST.json').read_text(encoding='utf8'))
    for relative, record in manifest['files'].items():
        path = (root/relative).resolve()
        if root not in path.parents:
            raise ValueError('Invalid rule path: '+relative)
        raw = path.read_bytes()
        if len(raw) != record['bytes'] or hashlib.sha256(raw).hexdigest() != record['sha256']:
            raise ValueError('Rule file differs from manifest: '+relative)
    actual = {p.relative_to(root).as_posix() for p in root.rglob('*')
              if p.is_file() and p.suffix in ('.galaxy', '.xml', '.txt', '.json')
              and p.name != 'MANIFEST.json'}
    if actual != set(manifest['files']):
        raise ValueError('Rule bundle file list differs from manifest')
    catalog = Catalog(root)
    if catalog.fingerprint != manifest['catalog_fingerprint']:
        raise ValueError('Rule catalog fingerprint differs from manifest')
    return dict(files=len(manifest['files']), bytes=sum(r['bytes'] for r in manifest['files'].values()),
                catalog_fingerprint=catalog.fingerprint, verified=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path)
    print(json.dumps(verify(parser.parse_args().root)))
