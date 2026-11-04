import copy
from dataclasses import fields

import pytest

from sc2shop.native.live_rules import empty_plan,normalize,effective
from sc2shop.native.scoring import scoring_scope
from sc2shop.native.state import Card,Unit,Snapshot
from sc2shop.rl.live_environment import LiveTrainingEnv
from tests.rule_data import exact
from sc2shop.native.combat_power import final_power


def env_with(units,upgrades):
    env=LiveTrainingEnv(power_scoring_v7=True,power_auras_v8=True,hero='雷诺')
    env.reset(17);env.state.hero='雷诺';env.state.board=[None]*8
    card=Card.from_template(env.rules.templates[2],1);card.units=[Unit(k) for k in units]
    card.upgrades=upgrades;card.rules=();env.state.board[1]=card
    return env,card


def activate(env,plan):
    doc,_=effective(normalize(plan,env.rules),0,env.rules)
    env._activate(env._compile(doc));env._live_pending=env._live_active
    return doc


def test_hot_units_default_clear_public_temporary_and_concentration():
    env,card=env_with(['VoidRay'],[18,17]);before=env.power()
    plan=empty_plan();plan['revision']=1
    plan['permanent']['buff_coefficients']={'18':{'units':{'VoidRay':.4}}}
    activate(env,plan)
    assert env.power()==pytest.approx(400*(1+.125+.4)*1.02)
    with scoring_scope(env) as scope:assert scope.card(card).concentration_multiplier==1.02
    assert final_power(env)==env.power()
    # Temporary exploration only changes training reward, not permanent public scores.
    permanent=final_power(env)
    plan['revision']=2;plan['temporary']=[dict(id='temporary-crystal',start_update=0,end_update=10,buff_coefficients={'18':{'units':{'VoidRay':.6}}})]
    activate(env,plan)
    assert env.power()==pytest.approx(400*(1+.125+.6)*1.02)
    assert final_power(env)==permanent
    plan=empty_plan();plan['revision']=3;activate(env,plan)
    assert env.power()==before


def test_other_flat_buffs_use_same_hot_table():
    env,card=env_with(['Marine','Tempest2'],[17])
    plan=empty_plan();plan['revision']=1
    plan['permanent']['buff_coefficients']={'17':{'default':.2,'units':{'Tempest2':.4}}}
    activate(env,plan)
    assert env.power()==pytest.approx(550+.2*50+.4*500)
    plan['revision']=2;plan['permanent']['buff_coefficients']['17']={'default':0.,'units':{'Tempest2':0.}}
    card.upgrades=[17,18];activate(env,plan)
    with scoring_scope(env) as scope:assert scope.card(card).concentration_multiplier==1.


def test_hot_drug_default_keeps_nonbiological_half_strength():
    env,card=env_with(['Marine','Immortal'],[10])
    plan=empty_plan();plan['revision']=1;plan['permanent']['buff_coefficients']={'10':{'default':.2}}
    activate(env,plan)
    values=env.power_unit_values
    fraction=env.rules.economic_unit_values['Immortal']/(env.rules.economic_unit_values['Marine']+env.rules.economic_unit_values['Immortal'])
    assert env.power()==pytest.approx(values['Marine']*1.2+values['Immortal']*(1-.3*fraction)*1.1)


def test_hot_swap_is_staged_until_reset_and_snapshot_retains_active_pending():
    env,card=env_with(['Tempest2'],[18]);before=env.power()
    plan=empty_plan();plan['revision']=1;plan['permanent']['buff_coefficients']={'18':{'units':{'Tempest2':.45}}}
    doc,_=effective(normalize(plan,env.rules),0,env.rules)
    assert env.stage_live_rules(doc)!=doc['revision']
    assert env.power()==before
    saved=env.replay_state();env.restore_replay(saved)
    assert exact(env.replay_state(),saved)
    env.reset(19)
    assert env.live_rules_active['revision']==doc['revision']
    assert env.protocol['void_crystal']['unit_coefficients']['Tempest2']==.45


@pytest.mark.parametrize('v7',[True,False])
def test_addon_hot_coefficient_keeps_matching_two_stack_cap_and_public_layer(v7):
    env,recipient=env_with(['Marine','Reactor'],[])
    env.power_scoring_v7=v7
    support=Card.from_template(env.rules.templates[2],2)
    support.units=[Unit('Marine'),Unit('Reactor')];support.upgrades=[14];support.rules=()
    env.state.board[2]=support
    def link():
        with scoring_scope(env):return env.card_power(recipient)
    assert link()==pytest.approx(50*1.075)
    plan=empty_plan();plan['revision']=1
    plan['permanent']['buff_coefficients']={'14':{'default':.1}}
    activate(env,plan)
    assert link()==pytest.approx(50*1.1)
    env.state.board[3]=copy.deepcopy(support);env.state.board[4]=copy.deepcopy(support)
    assert link()==pytest.approx(50*1.2)
    assert env.protocol['addon_synergy_coefficient']==.1
    assert env.protocol['addon_synergy_max_stacks']==2
    plan['revision']=2
    plan['temporary']=[dict(id='link-explore',start_update=0,end_update=10,
        buff_coefficients={'14':{'default':.2}})]
    activate(env,plan)
    with scoring_scope(env,unit_values=env.public_unit_values):
        assert env.card_power(recipient)==pytest.approx(50*1.2)
    assert link()==pytest.approx(50*1.4)
    recipient.units=[Unit('Marine'),Unit('TechLab')]
    assert link()==pytest.approx(50)  # reactor sources do not buff a tech-lab card


def test_addon_zero_hot_coefficient_removes_concentration_and_replay_is_stable():
    env,card=env_with(['Marine','Reactor'],[14,17])
    plan=empty_plan();plan['revision']=1
    plan['permanent']['buff_coefficients']={'14':{'default':0.}}
    before=env.replay_state()
    desired,_=effective(normalize(plan,env.rules),0,env.rules)
    env.stage_live_rules(desired)
    with scoring_scope(env) as context:
        assert context.card(card).addon_bonus==.075
        assert context.card(card).concentration_multiplier==1.02
    staged=env.replay_state();env.restore_replay(staged)
    assert exact(env.replay_state(),staged)
    assert exact(env.replay_state()['snapshot'],staged['snapshot'])
    env._activate(env._live_pending)
    with scoring_scope(env) as context:
        assert context.card(card).addon_bonus==0.
        assert context.card(card).concentration_multiplier==1.
    plan['revision']=2
    plan['permanent']['buff_coefficients']={'14':{'default':0.,'units':{'Marine':.125}}}
    activate(env,plan)
    with scoring_scope(env) as context:
        assert context.card(card).addon_bonus==.125
        assert context.card(card).concentration_multiplier==1.02
    assert before['seed']==staged['seed']
