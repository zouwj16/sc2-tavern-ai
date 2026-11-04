"""Offline static inventory export; never used by the handwritten environment.

The old environment supplies card/catalog metadata, not translated executable
code. Rule behavior must be implemented and reviewed by hand.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def export(output, overwrite=False):
    from sc2shop.rl.environment import TrainingEnv
    from sc2shop.galaxy import Array, Record
    env = TrainingEnv()
    env.reset(17)
    runtime = env.runtime
    def plain(value):
        if isinstance(value, Record):
            return {runtime.names_reverse.get(k, k):plain(v) for k,v in value.fields.items()}
        if isinstance(value, Array):
            return {'size':value.size, 'values':{str(k):plain(v) for k,v in value.data.items()}}
        if isinstance(value, (tuple,list)):return [plain(v) for v in value]
        if isinstance(value, dict):return {str(k):plain(v) for k,v in value.items()}
        if value is None or isinstance(value,(str,int,float,bool)):return value
        raise TypeError(type(value).__name__)
    templates = runtime.get('gv_所有卡牌模板')
    metadata = runtime.get('gv_已设计的卡牌模板的辅助信息')
    cards = []
    for index,card in sorted(templates.data.items()):
        if index>0 and card['lv_index']:
            cards.append({'id':index,'card':plain(card),'metadata':plain(metadata[index])})
    enums = {runtime.names_reverse.get(k,k):v for k,v in runtime.vm.globals.items()
             if runtime.names_reverse.get(k,k).startswith('ge_') and isinstance(v,(str,int,float,bool))}
    packs = {str(i):{'identity':plain(runtime.get('gv_CardPacks')[i]),
                    'pool_policy':plain(runtime.get('gv_CardPacks2')[i])}
             for i in range(1,runtime.get('gv_CardPackNumber')+1)}
    for pack in packs.values():
        pack['identity'].pop('lv_启用')  # Episode selection is not static metadata.
    globals_ = {}
    for name in ('gv_玩家的酒馆等级','gv_玩家的晶体矿数','gv_玩家的晶体矿上限',
                 'gv_玩家的升级费用','gv_玩家的瓦斯数','gv_玩家升级需要的瓦斯数',
                 'gv_卡牌的升级数量的当前上限','gv__card_count_in_shop'):
        globals_[name] = runtime.get(name)[1] if isinstance(runtime.get(name),Array) else runtime.get(name)
    # Explicit allowlist: do not mistake player counters or UI handles for
    # static declarations. These entries cannot execute effects.
    arrays = {name:plain(runtime.get(name)) for name in (
        'gv_精英单位类型','gv_原始单位类型','gv_所有卡牌升级',
        'gv_所有卡牌升级对应行为','gv_卡牌可用升级池',
        'gv_卡牌可用升级池容量','gv_cardTemplateTags')}
    units = {}
    catalog = runtime.host.catalog
    for name in env.schema['units']:
        units[name] = dict(minerals=float(catalog.cost(name,'Minerals')),
                          gas=float(catalog.cost(name,'Vespene')),
                          attributes={attribute:catalog.attribute(name,attribute)
                                      for attribute in ('Light','Armored','Biological','Mechanical',
                                                        'Psionic','Massive','Heroic','Structure')})
    rule_root=env.root
    manifest=(rule_root/'MANIFEST.json').read_bytes()
    result=dict(format_version=1,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=str(ROOT),text=True).strip(),
                rule_manifest_sha256=hashlib.sha256(manifest).hexdigest(),map_sha256=env.info()['map_script_sha256'],
                catalog_sha256=runtime.host.catalog.fingerprint,schema=env.schema,
                map_raw_sha256=hashlib.sha256((rule_root/'extracted/MapScript.galaxy').read_bytes()).hexdigest(),
                enums=enums,cards=cards,packs=packs,reset_player_values=globals_,static_arrays=arrays,units=units)
    from sc2shop.rl.environment import PLAYER_GLOBALS
    result['observation_defaults'] = {
        'player':{name:env._p(name) for name in PLAYER_GLOBALS + tuple(env.counter_names)},
        'positions':{name:[env._p(name)[i] for i in range(size)] for name,size in env.position_arrays}}
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists() and not overwrite:raise FileExistsError(output)
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    output.with_suffix('.sha256').write_text(hashlib.sha256(output.read_bytes()).hexdigest()+'\n',encoding='ascii')
    effects={c['card']['lv_specialString'] for c in cards}
    print(json.dumps(dict(cards=len(cards),effect_strings=len(effects),manifest_sha256=result['rule_manifest_sha256'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--overwrite',action='store_true')
    args=parser.parse_args()
    export(args.output,args.overwrite)
