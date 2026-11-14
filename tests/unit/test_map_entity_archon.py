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


def test_artanis_guard_appends_an_observation_role_after_original_effects(tmp_path):
    from sc2shop.gpu.role_ids import ARTANIS_GUARD_ROLE_ID

    code = """struct Card {
        int lv_index; int lv_units; int lv_effects; int lv_star; int lv_race;
        int lv_Identify; int lv_Identify2; bool lv_evolved; bool lv_evolved2;
        bool lv_evolved3; bool lv_unitType3; bool lv_units2;
        int[21] lv_customValue1; int lv_customValue2; int lv_customValue3;
        int lv_customValue4; int lv_customValue5; int lv_customValue6;
        int[11] lv_effect;
    };
    Card[17][8] gv_cards_of_players;
    int[59] n5_templates; int[4] n5_roleIds; int[4][4] n5_roleVariants;
    int n5_roleCount; int n4_behavior; bool n4_guard; bool n4_dark;
    string n4_adapterError;
    """ + Path('scripts/map_policy/entity/native_board.galaxy.in').read_text('utf8')
    path = tmp_path/'board.galaxy'
    path.write_text(code, encoding='utf8')
    vm = VM(Program(path), None)
    g = vm.globals

    def decode(player, card):
        g['n4_guard'] = card['lv_evolved']
        g['n5_roleCount'] = 2 if card['lv_index'] == 146 else 1
        g['n5_roleIds'][0] = card['lv_index']
        g['n5_roleIds'][1] = 146
        g['n5_roleVariants'][1][0] = 3
        return True

    vm.overrides.update(N4ModelTemplate=lambda v:v, N4DecodeCard=decode,
                        N5ReadRoles=lambda:True, N5NativeBehavior=lambda v:v, BoolToInt=int)
    for slot, card_id, guard in ((1, 12, True), (2, 146, True), (3, 64, False)):
        card = g['gv_cards_of_players'][1][slot]
        card['lv_index'], card['lv_evolved'] = card_id, guard
    assert vm.call('N5ReadNativeBoard', 1)
    assert [g['n5_templates'][i] for i in range(14,17)] == [12,146,64]
    expected = ([12,ARTANIS_GUARD_ROLE_ID,0,0], [146,146,ARTANIS_GUARD_ROLE_ID,0], [64,0,0,0])
    for row, roles in enumerate(expected):
        assert [g['n5_templates'][31+4*row+i] for i in range(4)] == roles
        assert [g['n5_boardRaw'][row][75+5*i] for i in range(4)] == roles
    assert g['n5_boardRaw'][1][81] == 3
    assert [g['n5_boardGuard'][i] for i in range(3)] == [True, True, False]
