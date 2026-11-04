"""Freeze maximum battle-weapon ranges for conditional airdrop scoring."""
from pathlib import Path
import json
import sys
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from sc2shop.catalog import Catalog
from sc2shop.native.rules import load_rules


def main():
    root=ROOT/'sc2shop/rules';catalog=Catalog(root);rules=load_rules()
    weapons={};defaults={}
    bases=[root/'dependencies/official'/layer/'base.sc2data' for layer in catalog.layers]
    bases += [root/'dependencies/成就/Base.SC2Data',root/'extracted/Base.SC2Data']
    for base in bases:
        for path in Catalog.layer_files(base):
            for node in ET.fromstring(path.read_bytes()):
                if not node.tag.startswith('CWeapon'):continue
                if node.get('id'):weapons.setdefault(node.get('id'),[]).append(node)
                elif node.get('default')=='1':defaults.setdefault(node.tag,[]).append(node)
    def field(name):
        records=weapons[name]
        for node in reversed(records):
            value=node.find('Range')
            if value is not None:return float(value.get('value'))
        parent=next((n.get('parent') for n in reversed(records) if n.get('parent')),None)
        if parent:return field(parent)
        for kind in (records[-1].tag,'CWeapon'):
            for node in reversed(defaults.get(kind,[])):
                value=node.find('Range')
                if value is not None:return float(value.get('value'))
        raise ValueError('Weapon has no catalog range: '+name)
    result={};unresolved={}
    for kind in rules.units:
        battle=rules.economy['units'][kind]['display']
        links=[n.get('Link') for n in catalog.array(catalog.units,battle,'WeaponArray') if n is not None and n.get('Link')]
        missing=[link for link in links if link not in weapons]
        if missing:unresolved[kind]=missing
        result[kind]=max((field(link) for link in links if link in weapons),default=0.)
    output=ROOT/'sc2shop/native/data/weapon-ranges.json'
    output.write_text(json.dumps(dict(catalog_sha256=catalog.fingerprint,units=result,unresolved_weapon_links=unresolved),sort_keys=True,indent=2)+'\n','utf8')
    print('Exported',len(result),'unit ranges')


if __name__=='__main__':main()
