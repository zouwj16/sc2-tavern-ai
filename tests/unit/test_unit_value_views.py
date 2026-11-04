"""Original resource values and effective combat values stay explicit."""
import pytest

from sc2shop.rl.live_environment import LiveTrainingEnv
from sc2shop.native.champions import value as mechanic_value
from sc2shop.native.combat_power import raw_power, final_power, final_card_power
from sc2shop.native.live_rules import empty_plan, normalize, effective
from sc2shop.native.shield_melee import scene
from sc2shop.native.state import Card, Unit
from sc2shop.rl.reward_channels import PowerParts


def environment():
    env=LiveTrainingEnv(hero='雷诺',power_scoring_v7=True,power_auras_v8=True,
                        race_power_coefficients={'zerg':.5})
    env.reset(17);env.state.board=[None]*8
    for slot,kind in enumerate(('LurkerMP','Marine'),1):
        card=Card.from_template(env.rules.templates[2],slot)
        card.units=[Unit(kind),Unit(kind,phantom=True)];card.upgrades=[]
        env.state.board[slot]=card
    return env


def activate(env, value, *, temporary=False):
    plan=empty_plan();plan['revision']=1
    plan['permanent']['unit_values']={'LurkerMP':value}
    if temporary:
        plan['temporary']=[dict(id='exploration',start_update=0,end_update=20,
                                unit_values={'LurkerMP':value*2})]
    document,_=effective(normalize(plan,env.rules),0,env.rules)
    env._activate(env._compile(document))


@pytest.mark.parametrize('kind',['Lurker','LurkerBurrowed','LurkerMP','LurkerMPBurrowed'])
def test_lurker_defaults_have_only_raw_300_and_current_reward_500(kind):
    env=environment()
    assert env.rules.economic_unit_values[kind]==300
    assert env.rules.reward_unit_values[kind]==500
    assert env.public_unit_values[kind]==500
    assert env.power_unit_values[kind]==250  # zerg reward coefficient only


@pytest.mark.parametrize('value',[0,400,800])
def test_hot_values_change_combat_but_not_composition_or_mechanics(value):
    env=environment();before=scene(env)
    activate(env,value)
    assert scene(env)==before
    assert before['ground_only']==300 and before['total']==350
    assert before['fraction']==pytest.approx(300/350)
    coefficient=1-.3*300/350
    assert raw_power(env)==350
    assert mechanic_value(env,1)==300
    assert env.state.board[1].power(env.rules,())==300
    assert final_card_power(env,env.state.board[1])==pytest.approx(value*coefficient)
    assert final_power(env)==pytest.approx(value*coefficient+50)
    assert env.power()==pytest.approx(.5*value*coefficient+50)
    public=PowerParts(env,use_effective=False)
    assert public.identity is env.public_unit_values
    assert public.measure(env)['total']==pytest.approx(final_power(env))


def test_temporary_exploration_never_changes_public_or_raw_values():
    env=environment();activate(env,800,temporary=True)
    coefficient=1-.3*300/350
    assert env.public_unit_values['LurkerMP']==800
    assert env.power_unit_values['LurkerMP']==800  # 1600 temporary * .5 race
    assert final_power(env)==pytest.approx(800*coefficient+50)
    assert env.power()==pytest.approx(800*coefficient+50)
    assert raw_power(env)==350 and mechanic_value(env,1)==300


def test_zero_hot_value_cannot_enable_buff_concentration_from_default_table():
    from sc2shop.native.scoring import scoring_scope
    env=environment();activate(env,0)
    card=env.state.board[1];card.upgrades=[2,3]
    with scoring_scope(env) as context:
        assert context.card(card).concentration_multiplier==1.


@pytest.mark.parametrize('seed',[17,119,914])
def test_reward_override_preserves_observations_legal_actions_and_gameplay(seed):
    import random
    import numpy as np
    from tests.rule_data import exact
    base=LiveTrainingEnv(hero='雷诺',power_scoring_v7=True,power_auras_v8=True)
    changed=LiveTrainingEnv(hero='雷诺',power_scoring_v7=True,power_auras_v8=True)
    plan=empty_plan();plan['revision']=1;plan['permanent']['unit_values']={'LurkerMP':800,'Marine':1000}
    document,_=effective(normalize(plan,changed.rules),0,changed.rules)
    changed._live_pending=changed._compile(document)
    a,_=base.reset(seed);b,_=changed.reset(seed)
    rng=random.Random(seed)
    for _ in range(80):
        assert exact(a,b)
        action=rng.choice(np.flatnonzero(a['mask']).tolist())
        a,_,done_a,truncated_a,_=base.step(action)
        b,_,done_b,truncated_b,_=changed.step(action)
        assert (done_a,truncated_a)==(done_b,truncated_b)
        assert base.rng.getstate()==changed.rng.getstate()
        if done_a or truncated_a:break
