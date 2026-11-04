from pathlib import Path
from sc2shop.galaxy import Program, VM
from scripts.map_policy.v4.adapters.source import function_body


def test_viper_target_matches_native_positive_template_and_star(tmp_path):
    path=Path(__file__).resolve().parents[2]/'scripts/map_policy/v4/adapters/heroes.galaxy.in'
    body=function_body(path.read_text('utf8'),'N4ViperTargetAvailable')[2]
    names={'gf_获取玩家本轮对手':'Opponent','gv_存活玩家组':'alive','gv__upper_limit_of_player_cards':'limit','gv_cards_of_players':'cards','lv_index':'id','lv_star':'tier'}
    for old,new in names.items():body=body.replace(old,new)
    code='''struct Card { int id; int tier; }; Card[17][8] cards;
int alive; int limit=7; int opponent=2; bool living=true;
int Opponent (int player) { return opponent; }
bool PlayerGroupHasPlayer (int group, int player) { return living; }
'''+body
    fixture=tmp_path/'viper.galaxy';fixture.write_text(code,'utf8')
    vm=VM(Program(fixture),None);g=vm.globals
    assert not vm.call('N4ViperTargetAvailable',1)
    card=g['cards'][2][7]
    for template,tier,expected in ((1,1,True),(-3,6,False),(0,6,False),(1,0,False),(300,7,True)):
        card['id']=template;card['tier']=tier
        assert vm.call('N4ViperTargetAvailable',1)==expected
    g['living']=False;assert not vm.call('N4ViperTargetAvailable',1)
    g['living']=True
    for opponent in (0,-1,17):
        g['opponent']=opponent;assert not vm.call('N4ViperTargetAvailable',1)
