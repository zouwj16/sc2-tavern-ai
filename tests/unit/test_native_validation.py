"""Cached schema bounds must retain snapshot rejection and roundtrip behavior."""
import pytest

from sc2shop.native.state import actions
from sc2shop.native.environment import NativeEconomy
from sc2shop.rl.native_snapshot import encode


@pytest.fixture
def env():
    result = NativeEconomy()
    result.reset(97)
    return result


@pytest.mark.parametrize('action', [-1, len(actions()), len(actions()) + 1, 1.0, '1', None])
def test_restored_trace_rejects_invalid_action_ids(env, action):
    snapshot = env.get_state()
    snapshot.state.trace = [action]
    snapshot.state.steps = 1
    with pytest.raises(ValueError, match='^Invalid snapshot action trace$'):
        env.set_state(snapshot)


@pytest.mark.parametrize('trace', [[], [0], [len(actions()) - 1], [0, True, len(actions()) - 1] * 100])
def test_restored_trace_keeps_bounds_types_and_long_history(env, trace):
    snapshot = env.get_state()
    snapshot.state.trace = trace
    snapshot.state.steps = len(trace)
    env.set_state(snapshot)
    assert encode(env.get_state()) == encode(snapshot)


@pytest.mark.parametrize('change', ['duplicate', 'zero', 'past_end', 'missing'])
def test_restored_reward_allocation_still_rejects_invalid_indices(env, change):
    snapshot = env.get_state()
    indices = snapshot.state.reward_indices
    if change == 'duplicate':
        indices[-1] = indices[0]
    elif change == 'zero':
        indices[-1] = 0
    elif change == 'past_end':
        indices[-1] = 2001
    else:
        indices.pop()
    with pytest.raises(ValueError, match='^Invalid snapshot reward allocation stack$'):
        env.set_state(snapshot)


def test_restored_reward_indices_are_order_independent_and_trace_length_is_checked(env):
    snapshot = env.get_state()
    snapshot.state.reward_indices.reverse()
    env.set_state(snapshot)
    assert encode(env.get_state()) == encode(snapshot)
    snapshot.state.steps = 1
    with pytest.raises(ValueError, match='^Invalid snapshot trace length$'):
        env.set_state(snapshot)


@pytest.mark.parametrize('extended', [False, True])
def test_unchecked_internal_restore_preserves_wrappers_rng_and_graph_isolation(extended):
    import numpy as np
    from unittest.mock import patch
    from sc2shop.rl.live_environment import LiveTrainingEnv
    from sc2shop.native.live_rules import empty_plan, normalize, effective
    from tests.rule_data import exact
    options = dict(hero='雷诺', power_scoring_v7=True, power_auras_v8=True)
    if extended:
        options.update(action_hygiene=True, freeze_purchase_commitment=True, protoss_t6_entry_bonus=.5)
    strict, fast = LiveTrainingEnv(**options), LiveTrainingEnv(**options)
    if extended:
        plan=empty_plan();plan['revision']=1
        plan['permanent']['reward_parameters']=dict(round7_power_floor=5000,power_floor_penalty_coefficient=15.)
        document=effective(normalize(plan,strict.rules),0,strict.rules)[0]
        strict.stage_live_rules(document);fast.stage_live_rules(document)
    strict.reset(79);fast.reset(80)
    rng=np.random.default_rng(79)
    for _ in range(180):
        snapshot=strict.get_state()
        before=encode(snapshot)
        # No semantic validator or pool reconstruction/validation is consulted.
        with patch('sc2shop.native.validation.validate_state',side_effect=AssertionError('validation called')), \
             patch('sc2shop.native.pool.CardPool.restore',side_effect=AssertionError('pool validation called')), \
             patch('sc2shop.native.pool.CardPool.__init__',side_effect=AssertionError('pool rebuilt')):
            fast._restore_state_unchecked(snapshot)
        assert encode(fast.get_state())==before
        assert fast.pool.packs==strict.pool.packs
        legal=np.flatnonzero(strict.observe()['mask'])
        good=[i for i in legal if strict.actions[i].kind in ('buy','play','choose','end_turn')]
        action=int(rng.choice(good or legal))
        one,two=strict.step(action),fast.step(action)
        assert exact(one,two)
        assert encode(fast.get_state())==encode(strict.get_state())
        assert encode(snapshot)==before
        if one[2]:break
    assert strict.state.done
