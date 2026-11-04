from pathlib import Path
import re
from sc2shop.galaxy import Program,VM
from scripts.map_policy.entity.lobby import preferred_hero


def test_new_heroes_participate_in_native_offers_without_forcing(tmp_path):
    def ident(name):
        return ''.join(c if ord(c)<128 else c.encode('utf8').hex().upper() for c in name)
    code='''int c_playerTypeComputer=1;int c_n4HeroPreferenceRatio=4;
bool[17] n4_offeredSupported;int[17] n4_lobbyChosen;int n4_testHeroStart=-1;
int[17] gv_heroCountOfEachPlayer;int gv_已设计角色数量=49;int gv__玩家角色数量上限=100;
int gv_每个玩家可选角色数=2;bool gv_单角色标志位=false;int gv_新手固定英雄框=0;
int[17][12] gv_玩家的角色选项值;
struct Hero {int lv_角色id;};Hero[100] gv_所有已设计的玩家角色;
'''+preferred_hero()
    path=tmp_path/'lobby.galaxy'
    path.write_text(re.sub(r'\b\w+\b',lambda m:ident(m[0]),code),'utf8')
    vm=VM(Program(path),None);g=vm.globals
    g[ident('gv_heroCountOfEachPlayer')][1]=1
    g[ident('gv_玩家的角色选项值')][1][1]=46
    g[ident('gv_玩家的角色选项值')][1][2]=49
    for hero in (46,49):g[ident('gv_所有已设计的玩家角色')][hero][ident('lv_角色id')]=hero
    ranks={46:49,49:1}
    vm.overrides.update(N4LobbyAutomatic=lambda:True,PlayerType=lambda p:1,IntToString=str,
        DataTableGetInt=lambda scope,key:ranks[int(key.rsplit('/',1)[1])] if '/rank/' in key else int(key.rsplit('/',1)[1]),
        DataTableGetBool=lambda scope,key:True,RandomInt=lambda low,high:2)
    assert vm.call('N4PreferredHero',1,46)==49
    assert g['n4_offeredSupported'][1]
    # Repeated native callbacks retain an offered choice rather than rerolling.
    vm.overrides['RandomInt']=lambda *args:(_ for _ in ()).throw(AssertionError('reroll'))
    assert vm.call('N4PreferredHero',1,46)==49
