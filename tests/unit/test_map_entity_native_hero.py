import hashlib
import re
from sc2shop.galaxy import Program,VM
from sc2shop.gpu.tables import compile_tables
from scripts.map_policy.entity.native_hero import emit,identities
from sc2shop.native.heroes import IDS

REGISTRY={name:['ge_角色id_'+('航母新' if name=='航母' else name)] for name in IDS}


def machine(tmp_path):
    code,_=emit(compile_tables().hero_fields,REGISTRY)
    enum_names=list(dict.fromkeys(re.findall(r'ge_角色id_\w+',code)))
    enums={name:i+100 for i,name in enumerate(enum_names)}
    prefix='\n'.join('const int '+k+'='+str(v)+';' for k,v in enums.items())
    prefix+='''
int[1400] n5_features;string n4_adapterError;int[17] n4_heroStage;int[17] n4_heroSource;
bool[17][2] gv_角色技能已禁用;bool[17] gv_母舰核心核心超载;
bool[17][2] gv_先知允许放弃升级全额返还气体的次数;bool[17][9] gv_阿尔达瑞斯技能有效;
int gv_回合数=3;int gv_休伯利安点唱机复原技能标记=0;
int gv_卡牌模板数量=4;int gv_常规模板索引结束=3;
const int ge_卡牌识别符_无法进入卡池=2;const int ge_卡牌识别符_建筑卡=4;
struct Template {int lv_star;int lv_race;int lv_Identify;};Template[5] gv_所有卡牌模板;
'''
    code=prefix+'\n'+code
    identifiers={v:'test_'+hashlib.sha256(v.encode()).hexdigest()[:12]
                 for v in re.findall(r'\b\w+\b',code) if not v.isascii()}
    code=re.sub(r'\b\w+\b',lambda m:identifiers.get(m[0],m[0]),code)
    path=tmp_path/'hero.galaxy';path.write_text(code,encoding='utf8')
    vm=VM(Program(path),None)
    vm.overrides.update(BoolToInt=int,N5NormalizeInt=lambda n:n)
    return vm,identifiers,enums


def test_new_hero_identity_and_actual_state_fields(tmp_path):
    vm,names,enums=machine(tmp_path);g=vm.globals
    used=g[names['gv_角色技能已禁用']];used[1][1]=True
    g[names['gv_母舰核心核心超载']][1]=True
    g[names['gv_先知允许放弃升级全额返还气体的次数']][1][1]=True
    g[names['gv_阿尔达瑞斯技能有效']][1][8]=True
    for name,expected in [('母舰核心',45),('先知',46),('阿尔达瑞斯',47),('航母新',48),('执政官',49)]:
        vm.overrides['gf_playerToHeroId']=lambda *a,n=name:enums['ge_角色id_'+n]
        assert vm.call('N5NativeHeroId',1)==expected
        assert vm.call('N5ReadNativeHero',1)
        assert g['n5_heroRaw'][0]==(0 if expected==47 else 1)
        assert g['n5_heroRaw'][3]==(1 if expected in (45,46) else 0)
        assert g['n5_heroRaw'][78]==(1 if expected==47 else 0)
        assert g['n5_features'][238]==g['n5_heroRaw'][0]


def test_jukebox_expectation_does_not_restore_skill_and_history_is_native(tmp_path):
    vm,names,enums=machine(tmp_path)
    vm.overrides['gf_playerToHeroId']=lambda *a:enums['ge_角色id_休伯利安点唱机']
    g=vm.globals
    vm.overrides['N4ModelTemplate']=lambda actual:actual-1000
    g[names['gv_角色技能已禁用']][1][1]=True
    vm.call('N5RememberJukebox',1,1008)
    g[names['gv_回合数']]=16
    assert vm.call('N5ReadNativeHero',1)
    assert [g['n5_heroRaw'][i] for i in range(64,71)]==[14,0,1,8,0,3,0]
    assert g[names['gv_角色技能已禁用']][1][1] # Passing round 14 does not restore.
    g[names['gv_休伯利安点唱机复原技能标记']]=1
    g[names['gv_角色技能已禁用']][1][1]=False
    vm.call('N5RememberJukebox',1,1020)
    assert vm.call('N5ReadNativeHero',1)
    assert [g['n5_heroRaw'][i] for i in range(64,71)]==[14,1,2,8,20,3,16]


def test_hero_schema_excludes_legacy_available_and_clipping():
    code,audit=emit(compile_tables().hero_fields,REGISTRY)
    assert 'available' not in code and 'MinI(12' not in code
    assert not re.search(r'\b(?:int|bool|string|fixed)\s+native\b',code)
    assert all(x['index']<79 for x in audit)


def test_jukebox_race_matches_native_card_catalog_filter(tmp_path):
    vm,names,enums=machine(tmp_path);cards=vm.globals[names['gv_所有卡牌模板']]
    for i in range(1,5):cards[i]['lv_star']=6;cards[i]['lv_race']=3
    cards[1]['lv_Identify']=2;cards[2]['lv_Identify']=4;cards[3]['lv_star']=5
    assert not vm.call('N5JukeboxRaceAvailable',6,3) # Only eligible card is outside regular range.
    cards[3]['lv_star']=6
    assert vm.call('N5JukeboxRaceAvailable',6,3)
    assert not vm.call('N5JukeboxRaceAvailable',6,0)


def test_identity_uses_registration_not_display_name_as_identifier():
    source='\n'.join(f'Register(Internal{i},StringExternal("hero{i}"));' for i in IDS.values())
    from scripts.map_policy.entity.heroes63 import ACTIVE_MAP_IDS
    source+='\n'+'\n'.join(f'const int Internal{IDS[name]} = {actual};' for name,actual in ACTIVE_MAP_IDS.items())
    strings={f'hero{i}':name for name,i in IDS.items()}
    symbols={'Register':'gf_添加一个玩家角色',**{f'Internal{i}':f'ge_internal_{i}' for i in IDS.values()}}
    registry=identities(source,symbols,strings)
    assert len(registry)==64
    assert registry['航母']==['ge_internal_48'] and registry['SCV']==['ge_internal_27']
