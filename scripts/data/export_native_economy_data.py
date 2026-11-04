"""Offline static maxima and upgrade metadata; never exports executable rules."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    from sc2shop.rl.environment import TrainingEnv
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    env = TrainingEnv()
    env.reset(17)
    runtime, catalog = env.runtime, env.runtime.host.catalog
    units = {}
    for name in env.schema['units']:
        display = runtime.call('gf_展示单位修正', name)
        life = catalog.field(display, 'LifeMax')
        shields = catalog.field(display, 'ShieldsMax')
        units[name] = dict(display=display, life_max=None if life is None else float(life),
                           terrazine=float(catalog.cost(name, 'Terrazine')),
                           shields_max=0. if shields is None else float(shields),
                           special=runtime.call('gf_属于特殊单位', name), user1=catalog.attribute(name,'User1'))
    start, end = runtime.get('gv_effectPoolStart'), runtime.get('gv_effectPoolEnd')
    # Observation metadata for the miner replacement, not executable text.
    runtime.call('gf_EnterACardToABlankPosition', 1, 1, 1, True)
    runtime.call('gf_为玩家的上场卡牌添加升级', 1, 1, 25, True)
    miner_text = env._p('gv_cards_of_players')[1]['lv_specialString']
    result = dict(format_version=1, manifest_sha256=hashlib.sha256((env.root/'MANIFEST.json').read_bytes()).hexdigest(),
                  base_data_sha256=hashlib.sha256((ROOT/'sc2shop/native/data/rules-v1.json').read_bytes()).hexdigest(),
                  upgrade_ranges={str(i):[start[i],end[i]] for i in range(start.size)},
                  common=runtime.get('gv__Common'), primal=runtime.get('gv__Primal'),
                  amon=runtime.get('gv__Amon'), dark=runtime.get('gv__Dark'), ued=runtime.get('gv__UED'),
                  units=units, miner_effect_text=miner_text,
                  decline_upgrade_trigger=runtime.name('gt_玩家放弃升级获得1瓦斯'))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    fingerprint = hashlib.sha256(args.output.read_bytes()).hexdigest()
    args.output.with_suffix('.sha256').write_text(fingerprint+'\n', encoding='ascii')
    print(json.dumps(dict(units=len(units), sha256=fingerprint)))


if __name__ == '__main__':
    main()
