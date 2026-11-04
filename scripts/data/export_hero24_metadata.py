"""Resolve battle IDs and map ranged-unit predicates for hero reward scoring."""
from pathlib import Path
import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sc2shop.catalog import Catalog
from sc2shop.native.rules import load_rules


def export():
    root = ROOT / 'sc2shop/rules'
    catalog, rules = Catalog(root), load_rules()
    weapons = {}
    bases = [root/'dependencies/official'/layer/'base.sc2data' for layer in catalog.layers]
    bases += [root/'dependencies/成就/Base.SC2Data', root/'extracted/Base.SC2Data']
    for base in bases:
        for path in Catalog.layer_files(base):
            for elem in ET.fromstring(path.read_bytes()):
                if elem.tag.startswith('CWeapon') and elem.get('id'):
                    weapons.setdefault(elem.get('id'), []).append(elem)

    missing_links = set()
    def melee_weapon(name, seen=()):
        if name in seen:
            raise ValueError('Cyclic weapon inheritance: ' + name)
        if name not in weapons:
            # Source tests Options[2] != "1". An unresolved catalog field
            # yields an empty string, not a melee flag; retain that predicate.
            missing_links.add(name)
            return False
        records = weapons[name]
        for record in reversed(records):
            for node in reversed(record.findall('Options')):
                if node.get('index') in ('Melee', '2'):
                    return node.get('value') == '1'
        parent = next((r.get('parent') for r in reversed(records) if r.get('parent')), None)
        return melee_weapon(parent, seen + (name,)) if parent else False

    # Derive the hard-coded exceptional lists from the source rather than
    # treating a visible weapon as sufficient to identify a ranged unit.
    raw = (root/'extracted/MapScript.galaxy').read_bytes()
    symbols = json.loads((root/'analysis/symbols.json').read_text('utf-8-sig'))
    text = re.sub(r'\b[A-Za-z_][A-Za-z_0-9]*\b', lambda m: symbols.get(m[0], m[0]), raw.decode('utf-8-sig').replace('\r\n', '\n'))
    def exceptions(function):
        start = text.index('bool ' + function + ' (string lp_单位类型) {')
        body = text[start:text.index('\n}\n', start)]
        return set(re.findall(r'lp_单位类型 == "([^"]+)"', body))
    forced_melee = exceptions('gf_单位类型是近战单位') - {'Monitor'}
    excluded = exceptions('gf_单位类型是远程单位')
    result = {}
    for unit in rules.units:
        battle = rules.economy['units'][unit]['display']
        links = [node.get('Link', '') for node in catalog.array(catalog.units, battle, 'WeaponArray') if node is not None]
        links = [link for link in links if link]
        ranged = bool(links) and battle not in forced_melee | excluded and not all(melee_weapon(link) for link in links)
        # Zeratul uses the runtime TAG/TAG2 weapon validators, not the
        # separate type-level ranged predicate (which has hard-coded exceptions).
        shield_target = not any(not melee_weapon(link) for link in links)
        result[unit] = dict(battle=battle, ranged=ranged, biological=catalog.attribute(battle, 'Biological'),
                            zeratul_shield_target=shield_target)
    output = ROOT/'sc2shop/native/data/hero24-combat.json'
    data = dict(version=1, catalog_sha256=catalog.fingerprint, source_sha256=hashlib.sha256(raw).hexdigest(),
                unresolved_weapon_links=sorted(missing_links), units=result)
    encoded = (json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + '\n').encode('utf8')
    output.write_bytes(encoded)
    output.with_suffix('.sha256').write_text(hashlib.sha256(encoded).hexdigest() + '\n', 'ascii')
    print('Exported', len(result), 'battle-unit classifications')


if __name__ == '__main__':
    export()
