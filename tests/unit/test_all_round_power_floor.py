"""Every round has an independent optional floor; zero is disabled."""
from unittest.mock import patch
import pytest
from tests.unit.test_round_power_floor import make, document, action_for
from tests.rule_data import exact
from sc2shop.rl.net_objective import penalty


@pytest.mark.parametrize('round_number', range(1,16))
@pytest.mark.parametrize('power', [6000.,7000.,8000.])
def test_each_round_boundary_and_once(round_number,power):
    env=make({f'round{round_number}_power_floor':7000,'power_floor_penalty_coefficient':10})
    env.state.round=round_number
    with patch.object(env,'power',side_effect=lambda **kw: power if kw.get('unit_values') is env.public_unit_values else 90000.):
        env._record_round_score();env._record_round_score()
    assert set(env.round_power_floor_records)=={round_number}
    assert env.round_power_floor_records[round_number]==(power,max(0.,7000-power))


def test_all_rounds_state_snapshot_and_public_measurement():
    parameters={f'round{r}_power_floor':7000 for r in range(1,16)}
    parameters['power_floor_penalty_coefficient']=10
    base,changed=make(),make(parameters)
    delta=0.
    for _ in range(400):
        action=action_for(base);one,two=base.step(action),changed.step(action)
        assert exact(one[0],two[0]) and exact(base.state,changed.state)
        delta+=one[1]-two[1]
        if one[2]:break
    assert base.state.done and set(changed.round_power_floor_records)==set(range(1,16))
    assert delta==pytest.approx(changed.power_floor_penalty_total()/changed.scale)
    restored=make(parameters);restored.restore_replay(changed.replay_state())
    assert exact(changed.replay_state(),restored.replay_state())
    public={r:v[0] for r,v in changed.round_power_floor_records.items()}
    assert penalty(public,[.1]*15,[7000]*15,10)==pytest.approx(changed.power_floor_penalty_total())


def test_zero_removes_constraint_and_hot_plan_is_staged():
    params={f'round{r}_power_floor':7000 for r in range(1,16)}
    env=make(params)
    off=document(env,{f'round{r}_power_floor':0 for r in range(1,16)},2)
    env.stage_live_rules(off)
    assert env.power_floor_enabled
    env.reset(456)
    assert not env.power_floor_enabled
    for r in range(1,16):
        env.state.round=r;env._record_round_score()
    assert env.round_power_floor_records=={}


@pytest.mark.parametrize('key', ['round0_power_floor','round16_power_floor','round01_power_floor'])
def test_unsupported_round_rejected(key):
    env=make()
    with pytest.raises(ValueError,match='Unknown reward parameter'):
        document(env,{key:7000})
