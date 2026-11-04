"""Resolve combat weapons for melee eligibility and gravity anti-air support."""
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sc2shop.catalog import Catalog
from sc2shop.native.rules import load_rules
from sc2shop.native.hero24_rewards import metadata


def main():
    root = ROOT/'sc2shop/rules'
    catalog, rules = Catalog(root), load_rules()
    weapons, defaults = {}, {}
    bases = [root/'dependencies/official'/layer/'base.sc2data' for layer in catalog.layers]
    bases += [root/'dependencies/成就/Base.SC2Data', root/'extracted/Base.SC2Data']
    for base in bases:
        for path in Catalog.layer_files(base):
            for elem in ET.fromstring(path.read_bytes()):
                if not elem.tag.startswith('CWeapon'): continue
                if elem.get('id'): weapons.setdefault(elem.get('id'), []).append(elem)
                elif elem.get('default') == '1': defaults.setdefault(elem.tag, []).append(elem)
    def field(name, tag, seen=()):
        if name in seen or name not in weapons: raise ValueError('Unresolved weapon '+name)
        records = weapons[name]
        for record in reversed(records):
            node = record.find(tag)
            if node is not None and node.get('value') is not None: return node.get('value')
        parent = next((r.get('parent') for r in reversed(records) if r.get('parent')), None)
        if parent: return field(parent, tag, seen+(name,))
        for cls in dict.fromkeys([r.tag for r in reversed(records)]+['CWeapon']):
            for record in reversed(defaults.get(cls, [])):
                node = record.find(tag)
                if node is not None and node.get('value') is not None: return node.get('value')
        raise ValueError('Missing weapon field '+name+' '+tag)
    result = {}
    for kind, info in metadata().items():
        links = [n.get('Link') for n in catalog.array(catalog.units, info['battle'], 'WeaponArray') if n is not None and n.get('Link') and n.get('removed') != '1']
        filters = {link:field(link, 'TargetFilters') for link in links if link in weapons}
        def air(value):
            require, exclude = value.split(';')
            return 'Ground' not in require.split(',') and 'Air' not in exclude.split(',')
        result[kind] = dict(battle=info['battle'], weapons=filters,
            unresolved_weapons=[link for link in links if link not in weapons],
            melee=bool(links) and rules.unit_filters.ground[kind] and not rules.units[kind]['attributes']['Structure'] and not info['ranged'],
            anti_air=any(air(v) for v in filters.values()))
    target = ROOT/'sc2shop/native/data/shield-melee.json'
    raw = (json.dumps(dict(catalog_sha256=catalog.fingerprint, units=result), ensure_ascii=False, indent=2, sort_keys=True)+'\n').encode()
    target.write_bytes(raw); target.with_suffix('.sha256').write_text(hashlib.sha256(raw).hexdigest()+'\n')
    print('Exported',len(result),'unit classifications')


if __name__ == '__main__': main()
