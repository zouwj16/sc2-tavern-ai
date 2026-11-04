import hashlib
import re
from pathlib import Path
from sc2shop.galaxy import Program,VM


def machine(tmp_path):
    code='''int[17][15] gv_card_templates_of_players_in_shop;
bool[17][9] gv_阿尔达瑞斯技能有效;int[17] gv_飞蛇上次生效回合;int gv_回合数;
bool[17][301] gv_购买过的卡牌模板;bool[17][2] gv_角色技能已禁用;
int[17] gv_玩家目前卡牌价格不包括三连每次购买完之后就恢复为3;
int[17] gv_玩家目前三连价格每次购买完之后就恢复为3;
const int ge_角色id_解放者防卫模式=99;string gv__定点部署;
int[1400] n5_features;
'''+Path('scripts/map_policy/entity/native_prices.galaxy.in').read_text('utf8')
    names={v:'test_'+hashlib.sha256(v.encode()).hexdigest()[:12] for v in re.findall(r'\b\w+\b',code) if not v.isascii()}
    code=re.sub(r'\b\w+\b',lambda m:names.get(m[0],m[0]),code)
    path=tmp_path/'prices.galaxy';path.write_text(code,encoding='utf8')
    vm=VM(Program(path),None);g=vm.globals
    vm.overrides.update(BoolToInt=int,MaxI=max,N5NormalizeInt=lambda n:n,N5NativeHeroId=lambda p:47,gf_playerToHeroId=lambda *a:99)
    vm.overrides[names['gf_卡牌模板拥有某个子特效字符串']]=lambda *a:True
    g['gv_card_templates_of_players_in_shop'][1][1]=12
    g[names['gv_玩家目前卡牌价格不包括三连每次购买完之后就恢复为3']][1]=3
    g[names['gv_玩家目前三连价格每次购买完之后就恢复为3']][1]=4
    return vm,names


def test_aldaris_discount_and_empty_slot_clearing(tmp_path):
    vm,n=machine(tmp_path);g=vm.globals
    g[n['gv_阿尔达瑞斯技能有效']][1][1]=True
    vm.call('N5ReadNativePrices',1)
    assert g['n5_features'][354]==2 and g['n5_features'][362]==3
    assert vm.call('N5Quote',1,1,False)==2
    assert g[n['gv_玩家目前卡牌价格不包括三连每次购买完之后就恢复为3']][1]==3
    g['gv_card_templates_of_players_in_shop'][1][1]=0
    vm.call('N5ReadNativePrices',1)
    assert g['n5_features'][354]==g['n5_features'][362]==0
    assert vm.call('N5Quote',1,9,False)==0


def test_existing_hero_discounts_match_formula_and_floor(tmp_path):
    vm,n=machine(tmp_path);g=vm.globals
    g[n['gv_回合数']]=3
    for hero,discount in [(38,1),(43,1),(21,2),(7,1),(45,0)]:
        vm.overrides['N5NativeHeroId']=lambda p,h=hero:h
        assert vm.call('N5Quote',1,1,False)==3-discount
    vm.overrides['N5NativeHeroId']=lambda p:38
    vm.overrides['gf_playerToHeroId']=lambda *a:0
    assert vm.call('N5Quote',1,1,False)==4
    vm.overrides['N5NativeHeroId']=lambda p:21
    g[n['gv_玩家目前卡牌价格不包括三连每次购买完之后就恢复为3']][1]=1
    assert vm.call('N5Quote',1,1,False)==0
