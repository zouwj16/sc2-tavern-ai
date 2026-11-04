import hashlib
import re
from pathlib import Path
from sc2shop.galaxy import Program,VM


def machine(tmp_path):
    code='''struct Card {int lv_index;bool lv_evolved;int lv_race;int lv_location2;};
Card[17][8] gv_cards_of_players;bool[17][2] gv_角色技能已禁用;
int[17] n4_heroStage;int[17] n4_heroSource;bool[88] n4_mask;string n4_adapterError;
int[17] gv_玩家已选择的卡牌;int[17] gv_玩家已选择的陈列商品;
bool[17] gv_应用效果中;int[17] gv_效果发起卡;int[17][8] gv_应用效果按钮;
'''+Path('scripts/map_policy/entity/archon.galaxy.in').read_text('utf8')
    names={v:'test_'+hashlib.sha256(v.encode()).hexdigest()[:12] for v in re.findall(r'\b\w+\b',code) if not v.isascii()}
    code=re.sub(r'\b\w+\b',lambda m:names.get(m[0],m[0]),code)
    path=tmp_path/'archon.galaxy';path.write_text(code,encoding='utf8')
    vm=VM(Program(path),None);g=vm.globals
    vm.overrides.update(AbsI=abs,N5NativeHeroId=lambda p:49,N4VersionShopping=lambda p:True,N4ControlsPlayer=lambda p:True)
    cards=g['gv_cards_of_players'][1]
    for s,race in [(1,0),(2,1),(4,1),(6,1),(7,1)]:
        cards[s]['lv_index']=1;cards[s]['lv_race']=race;cards[s]['lv_location2']=100+s
        g[names['gv_应用效果按钮']][1][s]=s
    return vm,names


def test_first_mask_excludes_dead_ends_and_second_mask_excludes_cancel(tmp_path):
    vm,n=machine(tmp_path);g=vm.globals
    assert vm.call('N5CommitArchon',1,86)
    vm.call('N5ArchonMask',1)
    assert [i for i in range(88) if g['n4_mask'][i]]==[34,35]
    g['gv_cards_of_players'][1][2]['lv_evolved']=True
    vm.call('N5ArchonMask',1)
    assert not any(g['n4_mask'][i] for i in range(88))


def test_three_actions_delegate_to_native_selection_and_fusion(tmp_path):
    vm,n=machine(tmp_path);g=vm.globals;calls=[]
    def activate(p):
        calls.append('activate');g[n['gv_应用效果中']][p]=True
        g[n['gv_效果发起卡']][p]=g[n['gv_玩家已选择的卡牌']][p]
    def fuse(p,slot):
        calls.append(('fuse',slot));g['gv_cards_of_players'][p][slot]['lv_index']=0
        g[n['gv_角色技能已禁用']][p][1]=True;g[n['gv_应用效果中']][p]=False
    vm.overrides['N4InvokeHero']=activate
    vm.overrides[n['gf_应用效果对话框按钮监听事件']]=fuse
    assert vm.call('N5CommitArchon',1,86)
    assert calls==[]
    assert vm.call('N5CommitArchon',1,34)
    vm.call('N5ArchonMask',1)
    assert [i for i in range(88) if g['n4_mask'][i]]==[35]
    assert not vm.call('N5CommitArchon',1,85)
    assert vm.call('N5CommitArchon',1,35)
    assert calls==['activate',('fuse',2)]
    assert g['n4_heroStage'][1]==g['n4_heroSource'][1]==0
    assert not vm.call('N5ArchonAvailable',1)


def test_changed_source_instance_is_not_fused(tmp_path):
    vm,n=machine(tmp_path);g=vm.globals
    g['n4_heroStage'][1]=16;g['n4_heroSource'][1]=1;g['n5_archonSourceInstance'][1]=999
    assert not vm.call('N5ArchonTarget',1,2)
