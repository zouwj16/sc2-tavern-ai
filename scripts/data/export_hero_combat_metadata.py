"""Export resolved unit planes for hero ground-only modifiers."""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sc2shop.catalog import Catalog


def main():
    catalog = Catalog(ROOT / 'sc2shop/rules')
    planes = {}
    source = ROOT / "sc2shop/native/data/rules-v1.json"
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != source.with_suffix(".sha256").read_text("ascii").strip():
        raise ValueError("Static rules digest mismatch")
    for unit in json.loads(raw)["units"]:
        ground = catalog.field(unit, 'PlaneArray', 'Ground')
        air = catalog.field(unit, 'PlaneArray', 'Air')
        planes[unit] = {'ground': ground == '1', 'air': air == '1'}
    output = ROOT / 'sc2shop/native/data/hero-combat-v1.json'
    data = dict(version=1, catalog_sha256=catalog.fingerprint, planes=planes)
    raw = (json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode('utf8')
    output.write_bytes(raw)
    output.with_suffix('.sha256').write_text(hashlib.sha256(raw).hexdigest() + '\n', 'ascii')


if __name__ == '__main__':
    main()
