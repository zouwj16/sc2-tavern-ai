from pathlib import Path
import re
from sc2shop.galaxy import Program,VM


def identifier(name):
    return ''.join(c if ord(c)<128 else c.encode('utf8').hex().upper() for c in name)


def machine(tmp_path,hero=10):
    code='''bool n5_snapshotReady=true;bool[88] n4_mask;int[1] n4_heroes;
int[2] n4_heroStage;bool n4_pending;int n4_choice;int n4_choiceCount;int n4_targetOrigin;
int[7][95] n5_boardRaw;int[59] n5_templates;int[60] n5_heroRaw;
int[10][8] n5_menuRaw;int[8] n5_choiceRaw;int[2][9] n5_selectionMemory;
fixed[1][46] n4_heroFeatures;int[2] n4_lastRound;int[2] n4_turnActions;int gv_回合数=8;
bool[2] gv_选择场上位置中;bool[2] gv_应用效果中;int[2] gv_效果发起卡;
trigger[2] gv_应用效果触发器;
int[2] gv_卡牌的升级数量的当前上限;int[2] gv_本回合进化腔免费刷新次数;
fixed[2] gv_玩家的晶体矿数;fixed[2] gv_玩家的瓦斯数;fixed[2] gv_玩家升级需要的瓦斯数;
bool[2] gv_陈列商品被锁定;bool[2] gv_阻止玩家刷新;bool[2] gv_阻止购买卡牌;
int[2] gv_玩家免费刷新次数;fixed[2] gv_玩家主动刷新陈列商品需要晶体矿数;
bool[2] gv_本次升级酒馆等级可进行;int[2] gv_玩家的酒馆等级;fixed[2] gv_玩家的升级费用;
int[2][15] gv_card_templates_of_players_in_shop;
struct Card {int lv_index;int lv_effects;};Card[2][8] gv_cards_of_players;
struct Template {int lv_Identify;};Template[301] gv_所有卡牌模板;
string n4_adapterError;
'''+Path('scripts/map_policy/entity/native_actions.galaxy.in').read_text('utf8')
    path=tmp_path/'actions.galaxy';path.write_text(re.sub(r'\b\w+\b',lambda m:identifier(m[0]),code),encoding='utf8')
    vm=VM(Program(path),None);g=vm.globals
    vm.overrides.update(N5NativeHeroId=lambda p:hero,N4VersionShopping=lambda p:True,BoolToInt=int,
        N4ReadHero=lambda p:None,N5Quote=lambda p,s,triple:2 if not triple else 3,
        N4HeroTarget=lambda p,stage,s:False,N4KerriganDeploymentAllowed=lambda p,s:True,
        N5TargetKind=lambda t:1,N5TargetSlotAllowed=lambda p,s,k,o:s==2,N4MaskEvolution=lambda p:None,
        N5ArchonAvailable=lambda p:True,N5ArchonTarget=lambda p,s:s in (2,3),
        **{identifier('gf_卡牌模板能否够凑成三连'):lambda p,a:False})
    g[identifier('gv_卡牌的升级数量的当前上限')][1]=3
    g[identifier('gv_玩家升级需要的瓦斯数')][1]=2
    g[identifier('gv_玩家主动刷新陈列商品需要晶体矿数')][1]=1
    return vm


def test_hatchery_target_required_or_empty_request_cancelled(tmp_path):
    vm=machine(tmp_path);g=vm.globals
    g[identifier('gv_应用效果中')][1]=True
    vm.overrides['N5TargetKind']=lambda t:12
    assert vm.call('N5ReadNativeMask',1,True,100)
    assert g['n4_mask'][35] and not g['n4_mask'][85]
    vm.overrides['N5TargetSlotAllowed']=lambda *args:False
    assert vm.call('N5ReadNativeMask',1,True,100)
    assert [i for i in range(88) if g['n4_mask'][i]]==[85]


def test_factory_and_sale_protection_follow_card_at_any_position(tmp_path):
    vm=machine(tmp_path);g=vm.globals
    for s in (1,4,7):g['n5_boardRaw'][s-1][0]=1;g['n5_boardRaw'][s-1][6]=6
    g['n5_boardRaw'][1][0]=1;g['n5_boardRaw'][1][5]=2
    g['n5_boardRaw'][2][0]=1
    assert vm.call('N5ReadNativeMask',1,False,100)
    assert not any(g['n4_mask'][s+19] for s in (1,2,4,7))
    assert g['n4_mask'][22]


def test_swann_activation_requires_a_target_allowed_by_entity_mask(tmp_path):
    vm=machine(tmp_path,35);g=vm.globals
    vm.overrides['N4HeroTarget']=lambda p,stage,s:s==4
    g['n4_heroFeatures'][0][0]=1 # Legacy availability alone is insufficient.
    g['n5_boardRaw'][3][0]=1;g['n5_boardRaw'][3][6]=6
    assert vm.call('N5ReadNativeMask',1,False,100)
    assert not g['n4_mask'][86]
    g['n5_boardRaw'][3][6]=0
    assert vm.call('N5ReadNativeMask',1,False,100)
    assert g['n4_mask'][86]
    g['n4_heroStage'][1]=13
    assert vm.call('N5ReadNativeMask',1,False,100)
    assert g['n4_mask'][37] and not g['n4_mask'][85]


def test_aldaris_purchase_uses_new_quote_and_auxiliary_empty_board(tmp_path):
    vm=machine(tmp_path,47);g=vm.globals
    g[identifier('gv_玩家的晶体矿数')][1]=2
    g['gv_card_templates_of_players_in_shop'][1][1]=5;g['n5_templates'][0]=5
    assert vm.call('N5ReadNativeMask',1,False,100)
    assert g['n4_mask'][4] and g['n4_mask'][12] and not g['n4_mask'][86]
    g[identifier('gv_所有卡牌模板')][5]['lv_Identify']=3
    assert vm.call('N5ReadNativeMask',1,False,100)
    assert not g['n4_mask'][4] and g['n4_mask'][12]


def test_oracle_and_archon_pending_masks_and_commit_routing(tmp_path):
    vm=machine(tmp_path,46);g=vm.globals
    g['n5_boardRaw'][0][0]=1;g['n5_boardRaw'][1][0]=1
    g[identifier('gv_cards_of_players')][1][2]['lv_effects']=3
    assert vm.call('N5ReadNativeMask',1,False,100) and g['n4_mask'][86]
    assert vm.call('N5TryCommit',1,86) and g['n4_heroStage'][1]==14
    assert vm.call('N5ReadNativeMask',1,False,100)
    assert g['n4_mask'][34] and not g['n4_mask'][35] and not g['n4_mask'][85]
    vm.overrides['N5NativeHeroId']=lambda p:49;g['n4_heroStage'][1]=16
    assert vm.call('N5ReadNativeMask',1,False,100)
    assert g['n4_mask'][35] and g['n4_mask'][36] and not g['n4_mask'][85]
    calls=[];vm.overrides['N5CommitArchon']=lambda p,a:calls.append((p,a)) or True
    assert vm.call('N5TryCommit',1,35) and calls==[(1,35)]


def test_pending_menu_survives_turn_limit_and_new_footer_routes(tmp_path):
    vm=machine(tmp_path);g=vm.globals
    g['n4_lastRound'][1]=8;g['n4_turnActions'][1]=100
    g['n4_choice']=2;g['n4_choiceCount']=1;g['n5_menuRaw'][0][4]=1;g['n5_choiceRaw'][5]=3
    assert vm.call('N5ReadNativeMask',1,False,100)
    assert g['n4_mask'][53] and g['n4_mask'][85] and not g['n4_mask'][0]
    calls=[];vm.overrides[identifier('gf_选择对话框执行下方按钮')]=lambda p,c:calls.append((p,c))
    assert vm.call('N5TryCommit',1,85) and calls==[(1,2)]
    g['n4_choice']=0
    assert vm.call('N5ReadNativeMask',1,False,100)
    assert [i for i in range(88) if g['n4_mask'][i]]==[0]
