"""Race reward interventions leave all policy inputs and game mechanics intact."""
import copy
import unittest

import numpy as np

from sc2shop.native.state import Action, Card, Unit
from sc2shop.rl.native_environment import NativeTrainingEnv


def equal_observations(a, b):
    assert a.keys() == b.keys()
    for key in a:
        if isinstance(a[key], list):
            assert len(a[key]) == len(b[key])
            for x, y in zip(a[key], b[key]):
                np.testing.assert_array_equal(x, y)
        else:
            np.testing.assert_array_equal(a[key], b[key])


class RewardOnlyObservationTests(unittest.TestCase):
    def environment(self, coefficients=None, hero=''):
        env = NativeTrainingEnv(race_power_coefficients=coefficients, hero=hero)
        env.reset(17)
        card = Card.from_template(env.rules.templates[2], 1)
        card.units = [Unit('Zealot'), Unit('Marine'), Unit('Zergling'), Unit('Zealot', True)]
        card.rules = ()
        card.upgrades = [4, 9, 28]
        env.state.board[1] = card
        return env

    def test_complete_observation(self):
        full = self.environment()
        reference = full.observe()
        for coefficients in ({'protoss': .5}, {'protoss': .5, 'zerg': .5}, {'protoss': 0, 'zerg': 0}):
            with self.subTest(coefficients=coefficients):
                weighted = self.environment(coefficients)
                self.assertNotEqual(full.power(), weighted.power())
                equal_observations(reference, weighted.observe())

    def test_hero_kerrigan_and_sacrifice(self):
        for hero in ('雷诺', '锻炉', '蟑螂', '护盾电池'):
            full = self.environment(hero=hero)
            half = self.environment(coefficients={'protoss': .5, 'zerg': .5}, hero=hero)
            for env in (full, half):
                env.state.hero_state['forge_points'] = 45
                env.state.board[1].units += [Unit('KerriganGhostLab'), Unit('KerriganChar')]
                env.state.positions['gv_献祭生命值'][1] = 6000
                env.state.positions['gv_献祭卡牌额外资源'][1] = 1234
            with self.subTest(hero=hero):
                self.assertNotEqual(full.power(), half.power())
                equal_observations(full.observe(), half.observe())

    def test_reward_cache_does_not_reach_observations(self):
        full, half = self.environment(), self.environment(coefficients={'protoss': .5})
        weighted = half.power()
        half._read_power_cache = {}
        self.assertEqual(half.power(), weighted)
        equal_observations(full.observe(), half.observe())
        self.assertEqual(half._read_power_cache, {'power': weighted})

    def test_same_actions_same_observations_different_rewards(self):
        full = self.environment()
        half = self.environment(coefficients={'protoss': .5, 'zerg': .5})
        rewards = [0., 0.]
        for _ in range(15):
            equal_observations(full.observe(), half.observe())
            a = full.step(Action('end_turn'))
            b = half.step(Action('end_turn'))
            equal_observations(a[0], b[0])
            self.assertEqual(a[2:4], b[2:4])
            self.assertEqual(full.rng.getstate(), half.rng.getstate())
            for env in (full, half):
                self.assertEqual(env.state.player, full.state.player)
                self.assertEqual(env.state.board, full.state.board)
            rewards[0] += a[1]
            rewards[1] += b[1]
        self.assertNotEqual(rewards[0], rewards[1])
        self.assertNotEqual(full.objective(), half.objective())

    def test_old_observation_protocol_requires_explicit_migration(self):
        env = self.environment()
        replay = env.replay_state()
        self.assertEqual(replay['protocol']['observation_encoding'], 'structured-v2')
        old = copy.deepcopy(replay)
        del old['protocol']['observation_encoding']
        with self.assertRaisesRegex(ValueError, 'protocol mismatch'):
            env.restore_replay(old)
        equal_observations(env.observe(), env.restore_replay(replay))


if __name__ == '__main__':
    unittest.main()
