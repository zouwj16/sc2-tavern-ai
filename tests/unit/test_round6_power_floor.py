"""Round-six shortfalls use public power without changing game state."""
from unittest.mock import patch
import pytest
from tests.unit.test_round_power_floor import make, document, action_for, PARAMETERS
from tests.rule_data import exact
from sc2shop.rl.net_objective import penalty


@pytest.mark.parametrize('power', [6000., 7000., 8000.])
def test_round6_boundary_once_and_snapshot(power):
    env = make(dict(PARAMETERS, round6_power_floor=7000))
    for _ in range(300):
        if env.state.round == 6:
            break
        env.step(action_for(env))
    assert env.state.round == 6
    with patch.object(env, 'power', side_effect=lambda **kw: power if kw.get('unit_values') is env.public_unit_values else 90000.):
        env._record_round_score()
        env._record_round_score()
    assert env.round_power_floor_records[6] == (power, 1.5 * max(0., 7000-power))
    assert env.round_scores[6] == 90000.
    restored = make(dict(PARAMETERS, round6_power_floor=7000))
    restored.restore_replay(env.replay_state())
    assert exact(env.replay_state(), restored.replay_state())


def test_round6_reward_only_and_hot_disable():
    base, changed = make(), make({'round6_power_floor':7000, 'power_floor_penalty_coefficient':10})
    delta = 0.
    for _ in range(400):
        action = action_for(base)
        one, two = base.step(action), changed.step(action)
        assert exact(one[0], two[0]) and exact(base.state, changed.state)
        delta += one[1]-two[1]
        if one[2]: break
    assert base.state.done and set(changed.round_power_floor_records) == {6}
    assert delta == pytest.approx(changed.power_floor_penalty_total()/changed.scale)
    changed.stage_live_rules(document(changed, {'round6_power_floor':0}, 2))
    changed.reset(125)
    assert not changed.power_floor_enabled


def test_round6_public_summary():
    assert penalty({6:6000,7:12000,8:15000,9:25000}, [.32]*15,
                   [0]*5+[7000,12000,15000,25000]+[0]*6, 10) == 3200
