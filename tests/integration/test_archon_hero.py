"""Public Archon decisions have finite progress and preserve ordered fusion."""
import json
import pytest
from sc2shop.native.state import Action,Card,Unit,InvalidAction
from sc2shop.native.mechanics import golden
from sc2shop.rl.native_environment import NativeTrainingEnv
from sc2shop.rl.native_snapshot import encode,decode


def fixture():
    env=NativeTrainingEnv(hero='执政官');env.reset(17)
    env.state.board=[None]*8
    def put(slot,race):
        template=next(t for t in env.rules.templates.values() if t.race==race and t.tier==1 and t.identity!=3)
        card=Card.from_template(template,slot);card.units=[Unit('Marine')]
        env.state.board[slot]=card
        return card
    return env,put


@pytest.mark.parametrize('a,b', [(1,2),(2,1),(3,4),(4,3),(6,7),(7,6)])
def test_direction_two_steps_save_restore_and_no_cancel_loop(a,b):
    env,put=fixture();first=put(a,0);second=put(b,1)
    first.units=[Unit('Marine')];second.units=[Unit('Zergling'),Unit('Zealot',True)]
    first.upgrades=[17];second.upgrades=[21]
    first.custom2=3;second.custom2=5;second.dark_container=True;second.unit_type3=True
    first.custom3=4;second.custom3=6
    rules=first.rules+second.rules
    env.state.positions['gv_献祭生命值'][a]=100;env.state.positions['gv_献祭生命值'][b]=200
    minerals=env.state.player['gv_玩家的晶体矿数'];gas=env.state.player['gv_玩家的瓦斯数']
    env.step(Action('hero_skill'))
    assert set(env.legal_actions())=={Action('position',a),Action('position',b)}
    env.step(Action('position',a))
    assert env.state.hero_state['source']==a
    assert env.legal_actions()==[Action('position',b)]
    saved=decode(json.loads(json.dumps(encode(env.get_state()))));env.set_state(saved)
    assert env.legal_actions()==[Action('position',b)]
    env.step(Action('position',b));card=env.state.board[a]
    assert env.state.board[b] is None and card.location==a
    assert card.rules==rules and card.gold and not golden(card) and card.identity==8
    assert [u.type for u in card.units]==['Marine','Zergling','Zealot']
    assert card.units[-1].phantom and card.upgrades==[17,21]
    # Removing adjacent B grants the surviving dark container one extra point.
    assert card.custom2==9 and card.custom3==10 and card.dark_container and card.unit_type3
    assert env.state.positions['gv_献祭生命值'][a]==300
    assert env.state.player['gv_玩家的晶体矿数']==minerals and env.state.player['gv_玩家的瓦斯数']==gas
    assert env.state.hero_state['used']==1 and env.state.hero_state['stage']==0
    assert Action('hero_skill') not in env.legal_actions()


def test_masks_exclude_dead_ends_same_race_gold_and_gaps():
    env,put=fixture();put(1,0);put(3,1)
    assert Action('hero_skill') not in env.legal_actions()
    middle=put(2,0);middle.gold=True
    assert Action('hero_skill') not in env.legal_actions()
    middle.gold=False
    env.step(Action('hero_skill'))
    assert set(env.legal_actions())=={Action('position',2),Action('position',3)}
    with pytest.raises(InvalidAction):env.step(Action('position',1))
    env.step(Action('position',2));assert env.legal_actions()==[Action('position',3)]


def test_round_rearms_once_without_allowing_refusion():
    env,put=fixture();put(1,0);put(2,1);put(4,0);put(5,2)
    for action in [Action('hero_skill'),Action('position',1),Action('position',2)]:env.step(action)
    assert Action('hero_skill') not in env.legal_actions()
    env.step(Action('end_turn'))
    while env.state.choices or env.state.target or env.state.selection:env.step(env.legal_actions()[0])
    assert not env.state.hero_state['used']
    env.step(Action('hero_skill'))
    assert set(env.legal_actions())=={Action('position',4),Action('position',5)}


def test_new_id_schema_and_default_budget():
    from sc2shop.native.heroes import IDS
    from sc2shop.rl.evaluation_sampling import DEFAULT_BUDGET
    env,_=fixture()
    assert IDS['执政官']==49 and DEFAULT_BUDGET==63*64
    assert env.schema['version']==16 and env.schema['hero_ids']['执政官']==49
