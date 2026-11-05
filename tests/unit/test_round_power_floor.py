"""Public end-of-round shortfalls change rewards, not gameplay or reporting."""
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from sc2shop.native.live_rules import empty_plan, normalize, effective
from sc2shop.rl.live_environment import LiveTrainingEnv
from sc2shop.rl.native_environment import PowerFloorSnapshot
from sc2shop.rl.native_snapshot import encode, decode
from sc2shop.rl.evaluation_metrics import RoundMeasurements
from tests.rule_data import exact


PARAMETERS = dict(round7_power_floor=5000,round8_power_floor=14000,round9_power_floor=22000,
                  power_floor_penalty_coefficient=15.)


def document(env, parameters, revision=1):
    plan=empty_plan();plan['revision']=revision
    plan['permanent']['reward_parameters']=parameters
    return effective(normalize(plan,env.rules),0,env.rules)[0]


def make(parameters=None):
    env=LiveTrainingEnv(hero='雷诺',power_scoring_v7=True,power_auras_v8=True,
                        early_tavern_bonuses=None,round_score_weights=[.1]*16,turn_action_limit=20)
    if parameters is not None:env.stage_live_rules(document(env,parameters))
    env.reset(123)
    return env


def action_for(env):
    legal=np.flatnonzero(env.observe()['mask'])
    return int(next((i for i in legal if env.actions[i].kind=='end_turn'),legal[0]))


def test_reward_only_actual_episode_and_public_metrics():
    base,changed=make(),make(PARAMETERS)
    a,b=RoundMeasurements(base),RoundMeasurements(changed)
    total_delta=0.
    for _ in range(400):
        action=action_for(base)
        before=changed.power_floor_penalty_total()
        one,two=base.step(action),changed.step(action)
        assert exact(one[0],two[0]) and one[2]==two[2]
        assert exact(base.state,changed.state)
        penalty=changed.power_floor_penalty_total()-before
        assert one[1]-two[1]==pytest.approx(penalty/changed.scale)
        total_delta+=one[1]-two[1]
        if one[2]:break
    assert base.state.done and changed.state.done
    assert set(changed.round_power_floor_records)=={7,8,9}
    assert total_delta==pytest.approx(changed.power_floor_penalty_total()/changed.scale)
    assert base.objective()-changed.objective()==pytest.approx(changed.power_floor_penalty_total())
    public_a, public_b = a.episode(), b.episode()
    for key in ('net_objective', 'power_floor_penalty'):
        public_a.pop(key)
        public_b.pop(key)
    assert exact(public_a, public_b)
    assert changed.info()['power_floor_penalty']>0


@pytest.mark.parametrize('round_number,threshold',[(7,5000),(8,14000),(9,22000)])
@pytest.mark.parametrize('difference',[-1000,0,1000])
def test_boundary_public_power_and_exactly_once(round_number,threshold,difference):
    env=make(PARAMETERS);env.state.round=round_number
    public=threshold+difference
    # A large temporary training value must not suppress a public-power deficit.
    with patch.object(env,'power',side_effect=lambda **kw: public if kw.get('unit_values') is env.public_unit_values else 90000):
        env._record_round_score()
        env._record_round_score()
    assert env.round_scores[round_number]==90000
    assert env.round_power_floor_records[round_number]==(public,1.5*max(0,-difference))


def test_staged_hot_update_snapshot_replay_and_disable():
    env=make(PARAMETERS)
    while 7 not in env.round_scores:env.step(action_for(env))
    total=env.power_floor_penalty_total()
    off=document(env,dict(PARAMETERS,power_floor_penalty_coefficient=0.),2)
    env.stage_live_rules(off)
    assert env.power_floor_enabled and env.power_floor_penalty_total()==total
    replay=env.replay_state()
    restored=make();restored.restore_replay(replay)
    assert exact(replay,restored.replay_state())
    assert restored.power_floor_penalty_total()==total
    restored.reset(124)
    assert not restored.power_floor_enabled and restored.power_floor_penalty_total()==0
    assert restored.live_rules_active['revision']==off['revision']
    assert not isinstance(restored.get_state().native,PowerFloorSnapshot)


def test_coefficient_and_threshold_hot_change_waits_for_next_game():
    env=make(PARAMETERS)
    new=document(env,dict(PARAMETERS,round7_power_floor=6000,power_floor_penalty_coefficient=2.),3)
    env.stage_live_rules(new)
    assert env.round_power_floor_thresholds==(0,)*6+(5000,14000,22000)+(0,)*7
    env.reset(125)
    env.state.round=7
    with patch.object(env,'power',return_value=1000):env._record_round_score()
    assert env.power_floor_penalty_total()==1000 # (6000-1000)*2*.1


def test_no_reward_inference_still_saves_penalty_and_invalid_record_rejected():
    env=make(PARAMETERS)
    while 7 not in env.round_scores:
        result=env._step(env.actions[action_for(env)],compute_reward=False)
        assert result[1] is None
    snapshot=decode(encode(env.get_state()))
    assert env.power_floor_penalty_total()>0
    restored=make();restored.set_state(snapshot)
    assert exact(env.get_state(),restored.get_state())
    record=snapshot.native.records[0]
    bad=replace(snapshot,native=replace(snapshot.native,records=((record[0],record[1],record[2]+1),)))
    with pytest.raises(ValueError,match='disagrees'):restored.set_state(bad)


@pytest.mark.parametrize('value',[-1,float('nan'),True,'1'])
def test_bad_hot_coefficient_rejected(value):
    env=make()
    with pytest.raises(ValueError):document(env,dict(PARAMETERS,power_floor_penalty_coefficient=value))

