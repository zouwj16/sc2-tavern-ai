from sc2shop.paths import resolve_data_root
"""Real catalog and reported native-call regression; never suppress effects."""
from pathlib import Path
import unittest

from sc2shop.host import Host
from sc2shop.galaxy import GalaxyError, UnsupportedNative
from sc2shop.rl.environment import TrainingEnv

ROOT = resolve_data_root()


class UnitTypePropertyTests(unittest.TestCase):
    def test_layered_maxima_and_strict_unknown_properties(self):
        host = Host(ROOT)
        for unit in ('KerriganGhostLab', 'Marine', 'HighTemplar', 'Zealot'):
            for field in ('LifeMax', 'ShieldsMax', 'EnergyMax'):
                actual = host.call('UnitTypeGetProperty', unit, host.constants['c_unitProp'+field])
                value = host.catalog.field(unit, field)
                self.assertEqual(actual, float(value) if value is not None else 0.0)
        self.assertEqual(host.call('UnitTypeGetProperty', 'KerriganGhostLab', 2), 1.0)
        self.assertGreater(host.call('UnitTypeGetProperty', 'HighTemplar', 6), 0)
        self.assertGreater(host.call('UnitTypeGetProperty', 'Zealot', 10), 0)
        with self.assertRaises(UnsupportedNative):
            host.call('UnitTypeGetProperty', 'Marine', -1)
        with self.assertRaises(GalaxyError):
            host.call('UnitTypeGetProperty', 'NonexistentUnitForRegression', 2)

    def test_reported_seed_1005_target_action_completes(self):
        env = TrainingEnv()
        obs, _ = env.reset(seed=1005)
        actions = [0, 0, 2, 0, 2, 0, 0, 2, 0, 2, 0, 4, 5, 34, 8, 35,
                   0, 29, 98, 6, 21, 8, 39, 4, 0, 5, 31, 98, 30, 127,
                   7, 96, 36, 21, 4, 40, 25, 34, 14, 41, 0, 3, 25, 5,
                   36, 26, 8, 2, 0, 1, 3, 0, 29, 98, 26, 7, 0, 33,
                   97, 26, 13, 6, 15, 23, 42]
        for action in actions:
            obs, _, _, _, _ = env.step(action)
        action = 37
        self.assertTrue(obs['mask'][action])
        before = env.runtime.host.native_calls['UnitTypeGetProperty']
        obs, reward, done, truncated, info = env.step(action)
        self.assertGreater(env.runtime.host.native_calls['UnitTypeGetProperty'], before)
        self.assertFalse(truncated)
        self.assertEqual(env.trace[-1], action)
        # Complete the episode through real end-turn effects after the repair.
        for _ in range(200):
            if done: break
            legal = [i for i, allowed in enumerate(obs['mask']) if allowed]
            action = 0 if obs['mask'][0] else legal[0]
            obs, reward, done, truncated, info = env.step(action)
        self.assertTrue(done)


if __name__ == '__main__':
    unittest.main()
