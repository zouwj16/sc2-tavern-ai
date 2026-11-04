"""Bundle exactly the rule sources read by the Python environment."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sc2shop.catalog import Catalog
from sc2shop.paths import require_runtime_data


NOTICE = """# Bundled rule sources

These are the original rule inputs used by the Python shop environment:

- `extracted/MapScript.galaxy`, map XML and localized strings: the locally
  supplied SC2 Tavern map, preserved byte for byte.
- `dependencies/official/`: StarCraft II catalog XML and native constant
  declarations exported from the local installation.
- `dependencies/成就/`: catalog rules from the map's achievement dependency.
- `analysis/symbols.json`: the identifier index generated from the map script.

`MANIFEST.json` records every input's relative path, size and SHA256.
No textures, models, audio, map archive, training history or checkpoints are
included. XML may refer to those assets, but the Python environment does not
load their binary files.

The repository's MIT license covers its original Python code. It does not
relicense these third-party map and game rule sources; their ownership remains
with their respective authors. This notice does not grant additional rights.
"""


def build(source, output):
    source = require_runtime_data(source)
    output = Path(output).resolve()
    if output.exists():
        raise ValueError('Choose a new output directory; existing rule bundles are preserved')
    catalog = Catalog(source)
    files = {source/'extracted/MapScript.galaxy', source/'analysis/symbols.json',
             source/'dependencies/official/mods/core.sc2mod/base.sc2data/triggerlibs/natives.galaxy'}
    bases = [source/'dependencies/official'/layer/'base.sc2data' for layer in catalog.layers]
    bases += [source/'dependencies/成就/Base.SC2Data', source/'extracted/Base.SC2Data']
    for base in bases:
        files.update(catalog.layer_files(base))
        if (base/'GameData.xml').is_file():
            files.add(base/'GameData.xml')
    files.update((source/'extracted/zhCN.SC2Data/LocalizedData').glob('*.txt'))
    files.update((source/'dependencies/official/mods/core.sc2mod/base.sc2data/triggerlibs/gamedata').glob('*.galaxy'))
    records = {}
    for path in sorted(files):
        relative = path.relative_to(source).as_posix()
        target = output/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        raw = path.read_bytes()
        target.write_bytes(raw)
        records[relative] = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    # Catalog ordering and fingerprints must survive the relocation exactly.
    if Catalog(output).fingerprint != catalog.fingerprint:
        raise ValueError('Bundled catalog differs from the source')
    manifest = dict(format_version=1, catalog_fingerprint=catalog.fingerprint, files=records)
    (output/'MANIFEST.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    (output/'NOTICE.md').write_text(NOTICE, encoding='utf8')
    (output/'__init__.py').write_text('"""Bundled rule inputs; ownership and provenance are documented in NOTICE.md."""\n', encoding='utf8')
    print(json.dumps(dict(files=len(records), bytes=sum(r['bytes'] for r in records.values()),
                         catalog_fingerprint=catalog.fingerprint), ensure_ascii=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT/'sc2shop/rules')
    args = parser.parse_args()
    build(args.source, args.output)
