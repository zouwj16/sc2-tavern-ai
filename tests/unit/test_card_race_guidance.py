import pytest

from sc2shop.native.combat_power import final_power
from sc2shop.native.live_rules import empty_plan,effective,normalize,validate_effective
from sc2shop.native.state import Card,Unit
from sc2shop.rl.live_environment import LiveTrainingEnv
from tests.rule_data import exact
from tests.rule_data import requires_rule_data

GUIDANCE=dict(id='neutral-guidance',start_update=0,end_update=2000,fade_updates=1000,
              card_race_multipliers={'neutral':1.5})


def plan_with(*layers):
    plan=empty_plan();plan['revision']=1;plan['temporary']=list(layers)
    return plan


def activate(env,plan,update=0):
    doc,_=effective(normalize(plan,env.rules),update,env.rules)
    env._activate(env._compile(doc));env._live_pending=env._live_active
    return doc


def board(env,*templates):
    env.state.board=[None]*8
    for slot,template in enumerate(templates):
        env.state.board[slot+1]=Card.from_template(env.rules.templates[template],slot+1)


@requires_rule_data
def test_fade_resolves_at_update_boundaries_and_unused_field_is_absent():
    env=LiveTrainingEnv(power_scoring_v7=True,power_auras_v8=True)
    plan=normalize(plan_with(GUIDANCE),env.rules)
    factors={u:effective(plan,u,env.rules)[0].get('card_race_multipliers') for u in (0,999,1000,1500,1999,2000)}
    assert factors[0]==factors[999]==factors[1000]=={'neutral':1.5}
    assert factors[1500]=={'neutral':1.25} and factors[1999]['neutral']==pytest.approx(1.0005)
    assert factors[2000] is None
    assert effective(plan,0,env.rules)[1]==1000 and effective(plan,1000,env.rules)[1]==1001
    assert 'card_race_multipliers' not in effective(normalize(empty_plan(),env.rules),0,env.rules)[0]
    with pytest.raises(ValueError):normalize(plan_with(dict(GUIDANCE,card_race_multipliers={'xelnaga':2})),env.rules)
    with pytest.raises(ValueError):
        bad=empty_plan();bad['permanent']['card_race_multipliers']={'neutral':1.5};normalize(bad,env.rules)
    doc=effective(plan,0,env.rules)[0]
    assert validate_effective(doc,env.rules)==doc


@requires_rule_data
def test_only_reward_power_of_neutral_template_cards_is_weighted():
    env=LiveTrainingEnv(power_scoring_v7=True,power_auras_v8=True,hero='雷诺')
    env.reset(17);env.state.hero='雷诺'
    board(env,73);neutral=env.power()
    board(env,2);terran=env.power()
    board(env,2,73);combined=env.power();public=final_power(env);obs=env.observe()
    assert neutral>0 and terran>0 and combined==pytest.approx(neutral+terran)
    activate(env,plan_with(GUIDANCE))
    assert env.power()==pytest.approx(terran+1.5*neutral)
    assert final_power(env)==public
    assert exact(obs,env.observe())
    # The template race decides; a card whose race field changes keeps its weight.
    env.state.board[2].race=0
    assert env.power()==pytest.approx(terran+1.5*neutral)
    activate(env,plan_with(GUIDANCE),update=1500)
    assert env.power()==pytest.approx(terran+1.25*neutral)
    activate(env,plan_with(GUIDANCE),update=2000)
    assert env.power()==pytest.approx(combined)


@requires_rule_data
def test_generated_cards_without_template_use_their_own_race():
    from sc2shop.native.mechanics import ensure_egg
    env=LiveTrainingEnv(power_scoring_v7=True,power_auras_v8=True,hero='雷诺')
    env.reset(17);env.state.hero='雷诺'
    board(env,73);neutral=env.power()
    slot,=ensure_egg(env);egg=env.state.board[slot]
    assert egg.template_id not in env.rules.templates and egg.race==1
    egg.units=[Unit('Roach')];unguided=env.power()
    assert unguided>neutral
    activate(env,plan_with(GUIDANCE))
    assert env.power()==pytest.approx(unguided+.5*neutral)
    activate(env,plan_with(dict(GUIDANCE,card_race_multipliers={'zerg':2.})))
    assert env.power()==pytest.approx(neutral+2*(unguided-neutral))


@requires_rule_data
def test_template_multiplier_overrides_the_race_factor():
    env=LiveTrainingEnv(power_scoring_v7=True,power_auras_v8=True,hero='雷诺')
    env.reset(17);env.state.hero='雷诺'
    board(env,73);dark=env.power()
    board(env,73,75);alarak=env.power()-dark
    assert dark>0 and alarak>0
    layer=dict(GUIDANCE,card_multipliers={'75':1})
    doc=activate(env,plan_with(layer))
    assert doc['card_multipliers']=={'75':1.}
    assert env.power()==pytest.approx(1.5*dark+alarak)
    with pytest.raises(ValueError):normalize(plan_with(dict(GUIDANCE,card_multipliers={'075':1})),env.rules)
    assert 'card_multipliers' not in effective(normalize(plan_with(GUIDANCE),env.rules),0,env.rules)[0]
