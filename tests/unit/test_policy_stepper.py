import json
from pathlib import Path

import numpy as np

from sc2shop.native.heroes import NAMES
from sc2shop.distillation.environment import load_environment
from sc2shop.native.state import InvalidAction
from sc2shop.rl.backends import make_environment
from sc2shop.rl.sampling.step_cache import PolicyStepper
from sc2shop.rl.config import env_config
from tests.rule_data import requires_rule_data


def equal_observations(a,b):
    assert a.keys()==b.keys()
    for key in a:
        if key=='sequences':
            assert all(np.array_equal(x,y) for x,y in zip(a[key],b[key]))
        else:assert np.array_equal(a[key],b[key]),key


@requires_rule_data
def test_shared_policy_stepper_preserves_trajectory_and_restore():
    root=Path(__file__).resolve().parents[2]
    config=load_environment(root, 'configs/training/distill_environment.json')
    rng=np.random.default_rng(125)
    for hero in NAMES[::11]:
        options=env_config(dict(config,hero=hero,hero_pool=[]))
        strict,fast=make_environment(options),make_environment(options)
        stepper=PolicyStepper(fast,InvalidAction)
        a,_=strict.reset(202610201);b,_=fast.reset(202610201);stepper.invalidate(b)
        for i in range(180):
            equal_observations(a,b)
            action=rng.choice(np.flatnonzero(a['mask']))
            left=strict.step(action);right=stepper.step(action)
            assert left[1:]==right[1:]
            a,b=left[0],right[0]
            if i==60:
                saved=fast.replay_state()
                b=fast.restore_replay(saved);stepper.invalidate(b)
            if left[2]:break
        assert strict.replay_state()==fast.replay_state()
