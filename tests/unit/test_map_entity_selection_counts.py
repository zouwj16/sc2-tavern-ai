from pathlib import Path
import re
from sc2shop.galaxy import Program,VM


def identifier(name):
    return ''.join(c if ord(c)<128 else c.encode('utf8').hex().upper() for c in name)


def machine(tmp_path):
    code='''bool[3] gv_选择场上位置中;bool[3] gv_定点部署中;
int[3] n4_heroStage;int[3] gv_部署卡牌模板索引;int[3] gv_当前定点部署的商店位置索引;
int[3][8] gv_选择场上位置按钮设定;fixed[1359] n5_features;string n4_adapterError;
struct Pack {bool lv_启用;};Pack[15] gv_CardPacks;int gv_CardPackNumber=14;
struct Card {int lv_units;};Card[3][10] gv_tempCard;
int[3] gv_玩家利用的临时卡牌数量;string[3] gv_本回合孵化的价值最高的单位;
int[3] gv_玩家已经存在的回合开始奖励字符串数量;
int[3] gv_玩家已经存在的回合结束奖励字符串数量;int[3] gv_战争动员单位数量记录;
'''
    for name in ('native_selection','native_global_counts'):
        code+=Path('scripts/map_policy/entity/'+name+'.galaxy.in').read_text('utf8')
    path=tmp_path/'context.galaxy'
    path.write_text(re.sub(r'\b\w+\b',lambda m:identifier(m[0]),code),encoding='utf8')
    vm=VM(Program(path),None)
    vm.overrides.update(N4ModelTemplate=lambda v:v-1000,N5NormalizeInt=lambda v:v,BoolToInt=int,
        DataTableGetInt=lambda _,key:1429 if key=='N5/source-unit/Marine' else 0)
    return vm


def test_selection_payload_retained_and_players_separate(tmp_path):
    vm=machine(tmp_path);g=vm.globals
    assert vm.call('N5ReadNativeSelection',1)
    assert [g['n5_features'][i] for i in (4,8,9,306)]==[0,0,0,0]
    g[identifier('gv_选择场上位置中')][1]=True
    g[identifier('gv_定点部署中')][1]=True
    g[identifier('gv_部署卡牌模板索引')][1]=1076
    g[identifier('gv_当前定点部署的商店位置索引')][1]=-1
    for s in range(1,8):g[identifier('gv_选择场上位置按钮设定')][1][s]=1 if s<6 else 2
    assert vm.call('N5ReadNativeSelection',1)
    expected=[1,1,1,1,1,2,2]
    assert [g['n5_features'][i] for i in range(306,313)]==expected
    g[identifier('gv_选择场上位置中')][1]=False
    g[identifier('gv_当前定点部署的商店位置索引')][1]=0
    assert vm.call('N5ReadNativeSelection',1)
    assert [g['n5_features'][i] for i in (4,8,9)]==[0,76,-1]
    # Hero position UI must not overwrite the most recent deployment state.
    g[identifier('gv_选择场上位置中')][1]=True;g['n4_heroStage'][1]=4
    assert vm.call('N5ReadNativeSelection',1)
    assert [g['n5_features'][i] for i in range(306,313)]==expected
    assert vm.call('N5ReadNativeSelection',2)
    assert [g['n5_features'][i] for i in (4,8,9,306)]==[0,0,0,0]


def test_selection_rejects_unknown_ui_and_bad_button(tmp_path):
    vm=machine(tmp_path);g=vm.globals
    g[identifier('gv_选择场上位置中')][1]=True
    assert not vm.call('N5ReadNativeSelection',1)
    g[identifier('gv_定点部署中')][1]=True
    g[identifier('gv_部署卡牌模板索引')][1]=1076
    g[identifier('gv_当前定点部署的商店位置索引')][1]=9
    g[identifier('gv_选择场上位置按钮设定')][1][4]=3
    assert not vm.call('N5ReadNativeSelection',1)
    assert g['n5_selectionMemory'][1][0]==0


def test_pack_bits_counts_and_source_unit_not_policy_vocabulary(tmp_path):
    vm=machine(tmp_path);g=vm.globals
    packs=(1,2,3,6,8,12)
    for p in packs:g['gv_CardPacks'][p][identifier('lv_启用')]=True
    g[identifier('gv_玩家利用的临时卡牌数量')][1]=1
    for i,n in enumerate((2,4)):g['gv_tempCard'][1][i]['lv_units']=n
    g[identifier('gv_本回合孵化的价值最高的单位')][1]='Marine'
    g[identifier('gv_玩家已经存在的回合开始奖励字符串数量')][1]=3
    g[identifier('gv_玩家已经存在的回合结束奖励字符串数量')][1]=4
    g[identifier('gv_战争动员单位数量记录')][1]=7
    for i in range(313,326):g['n5_features'][i]=99
    assert vm.call('N5ReadNativeGlobalCounts',1)
    assert [g['n5_features'][i] for i in (10,11,12,13,14,385)]==[3,4,6,1429,sum(1<<p for p in packs),7]
    assert [g['n5_features'][i] for i in range(326,338)]==[int(p in packs) for p in range(1,13)]
    assert all(g['n5_features'][i]==0 for i in range(313,326))
    g['gv_CardPacks'][13][identifier('lv_启用')]=True
    assert not vm.call('N5ReadNativeGlobalCounts',1)


def test_unknown_hatched_unit_and_temporary_capacity(tmp_path):
    vm=machine(tmp_path);g=vm.globals
    g[identifier('gv_本回合孵化的价值最高的单位')][1]='Unknown'
    assert not vm.call('N5ReadNativeGlobalCounts',1)
    g[identifier('gv_本回合孵化的价值最高的单位')][1]=''
    g[identifier('gv_玩家利用的临时卡牌数量')][1]=10
    assert not vm.call('N5ReadNativeGlobalCounts',1)
