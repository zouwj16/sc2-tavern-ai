from pathlib import Path
import re

from sc2shop.galaxy import Program, VM
from scripts.map_policy.entity.heroes63 import hero_limits
from scripts.map_policy.entity.lobby import preferred_hero
from scripts.map_policy.v4.adapters.source import function_body


def machine(tmp_path, count):
    episode=function_body(Path('scripts/map_policy/entity/native_episode.galaxy.in').read_text('utf8'),
                          'N5ReadNativeEpisode')[2]
    lobby=preferred_hero().replace('%64','%63').replace('model<=64','model<=63').replace('rank<=64','rank<=63')
    lobby=lobby.replace('!N4LobbyAutomatic()', '!N4LobbyAutomatic() || !N4TeamSeatAllowed(player)')
    runtime=hero_limits(episode+'\n'+lobby,count)
    prefix='''
int gv_回合数=3;int[17] gv_选择对话框有效索引列表长度;
bool[17][2] gv_战火xd;int[17] n4_steps;int[17] n4_lastRound;int[17] n4_turnActions;
fixed[1400] n5_features;string n4_adapterError;
int c_playerTypeComputer=1;int c_n4HeroPreferenceRatio=4;int n4_testHeroStart=-1;
bool[17] n4_offeredSupported;int[17] n4_lobbyChosen;int[17] gv_heroCountOfEachPlayer;
int gv_已设计角色数量=80;int gv__玩家角色数量上限=100;
int gv_每个玩家可选角色数=1;bool gv_单角色标志位=false;int gv_新手固定英雄框=0;
int[17][12] gv_玩家的角色选项值;
struct Hero {int lv_角色id;};Hero[100] gv_所有已设计的玩家角色;
'''
    def ident(name):return ''.join(c if ord(c)<128 else c.encode('utf8').hex().upper() for c in name)
    path=tmp_path/f'hero-limits-{count}.galaxy'
    path.write_text(re.sub(r'\b\w+\b',lambda m:ident(m[0]),prefix+runtime),encoding='utf8')
    vm=VM(Program(path),None)
    vm.overrides.update(N4VersionShopping=lambda p:True,N5NativeHeroId=lambda p:64,
        N5NormalizeInt=lambda n:n,BoolToInt=int,N4LobbyAutomatic=lambda:True,
        N4TeamSeatAllowed=lambda p:True,PlayerType=lambda p:1,IntToString=str,
        DataTableGetInt=lambda scope,key:64,DataTableGetBool=lambda scope,key:True)
    vm.globals[ident('gv_heroCountOfEachPlayer')][1]=1
    vm.globals[ident('gv_玩家的角色选项值')][1][1]=49
    vm.globals[ident('gv_所有已设计的玩家角色')][49][ident('lv_角色id')]=49
    return vm


def test_zagara_observation_and_offer_use_actor_vocabulary(tmp_path):
    for count in (63,64):
        vm=machine(tmp_path,count)
        assert vm.call('N5ReadNativeEpisode',1)==(count==64)
        assert vm.call('N4PreferredHero',1,7)==(49 if count==64 else 7)
        vm.overrides['N5NativeHeroId']=lambda p:65
        assert not vm.call('N5ReadNativeEpisode',1)


def test_expansion_preserves_team_eligibility(tmp_path):
    vm=machine(tmp_path,64)
    vm.overrides['N4TeamSeatAllowed']=lambda p:False
    assert vm.call('N4PreferredHero',1,7)==7
    assert not vm.globals['n4_offeredSupported'][1]
