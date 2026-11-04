"""Internal policy steps omit transactions while the public API stays atomic."""
from unittest.mock import patch
import numpy as np
import pytest

from sc2shop.native.state import InvalidAction
from sc2shop.rl.live_environment import LiveTrainingEnv
from sc2shop.rl.native_snapshot import encode
from sc2shop.rl.sampling.step_cache import PolicyStepper


def test_policy_step_does_not_save_a_rollback_snapshot_or_recheck_legality():
    env=LiveTrainingEnv(hero='雷诺',power_scoring_v7=True)
    obs,_=env.reset(123)
    stepper=PolicyStepper(env,InvalidAction);stepper.invalidate(obs)
    action=int(np.flatnonzero(obs['mask'])[0])
    with patch.object(env,'get_state',side_effect=AssertionError('rollback snapshot')), \
         patch.object(env,'legal_actions',side_effect=AssertionError('second legality pass')):
        # observe() legitimately calculates the next state's mask, through mask().
        # Use a wrapper that only blocks pre-action legality recomputation.
        with patch.object(env,'observe',return_value=obs):
            result=stepper.step(action)
    assert env.state.steps==1 and result[0] is obs


def test_public_step_still_restores_mutations_and_rng_after_an_error():
    env=LiveTrainingEnv(hero='雷诺',power_scoring_v7=True)
    obs,_=env.reset(123);before=encode(env.get_state())
    def broken(action):
        env.state.player['gv_玩家的晶体矿数']=999
        env.rng.random()
        raise RuntimeError('rule failure')
    with patch.object(env,'_apply',side_effect=broken):
        with pytest.raises(RuntimeError,match='rule failure'):
            env.step(int(np.flatnonzero(obs['mask'])[0]))
    assert encode(env.get_state())==before


def test_same_rule_internal_restore_does_not_recompile_or_reactivate_it():
    env=LiveTrainingEnv(hero='雷诺',power_scoring_v7=True)
    env.reset(123);snapshot=env.get_state()
    with patch.object(env,'_compile',side_effect=AssertionError('same edition compiled')), \
         patch.object(env,'_activate',side_effect=AssertionError('same edition activated')):
        env._restore_state_unchecked(snapshot)
    assert encode(env.get_state())==encode(snapshot)
