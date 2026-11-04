"""Export inherited catalog races once; no XML work in training workers."""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sc2shop.catalog import Catalog
from sc2shop.native.rules import CATALOG_SHA256, load_rules


def main():
    catalog = Catalog(ROOT / 'sc2shop/rules')
    assert catalog.complete_base and catalog.fingerprint == CATALOG_SHA256
    aliases = dict(Terr='terran', Terran='terran', Prot='protoss', Protoss='protoss',
                   Zerg='zerg', Neut='neutral', InfT='infested_terran', Campaign='other')
    units = {unit: aliases[catalog.field(unit, 'Race')] for unit in load_rules().units}
    data = dict(version=1, catalog_sha256=catalog.fingerprint, units=units)
    raw = (json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode('utf8')
    path = ROOT / 'sc2shop/native/data/unit-races-v1.json'
    path.write_bytes(raw)
    path.with_suffix('.sha256').write_text(hashlib.sha256(raw).hexdigest() + '\n', 'ascii')


if __name__ == '__main__':
    main()
