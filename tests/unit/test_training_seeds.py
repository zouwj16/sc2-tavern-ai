"""Training seeds extend past 10M into [1e9, 2e9) without touching evaluation seeds."""
import unittest

import numpy as np

from sc2shop.rl.evaluation import make_suite
from sc2shop.rl.sampling.vector import Slot, training_seed
from tests.rule_data import requires_rule_data

CONFIG = dict(backend='native', observation_encoding='structured-v2', hero_pool=None)


class TrainingSeedTests(unittest.TestCase):
    def test_mapping_is_identity_below_limit_then_jumps(self):
        self.assertEqual(training_seed(17), 17)
        self.assertEqual(training_seed(9_999_999), 9_999_999)
        self.assertEqual(training_seed(10_000_000), 1_000_000_000)
        self.assertEqual(training_seed(10_000_513), 1_000_000_513)
        self.assertEqual(training_seed(1_009_999_999), 1_999_999_999)
        for bad in (-1, 1_010_000_000):
            with self.assertRaises(ValueError):
                training_seed(bad)

    def test_training_never_uses_evaluation_seeds(self):
        evaluation = {c['seed'] for name, base in (('quick', 10_000_000), ('full', 11_000_000))
                      for c in make_suite(name, 4500, base)['cases']}
        evaluation |= set(range(20_000_000, 20_100_000))
        lo, hi = min(evaluation), max(evaluation)
        # Virtual seeds around the jump map either below 10M or at/above 1e9.
        for virtual in range(9_990_000, 10_010_000, 7):
            seed = training_seed(virtual)
            self.assertFalse(lo <= seed <= hi)

    @requires_rule_data
    def test_slot_crosses_the_limit_and_replays(self):
        slot = Slot(dict(CONFIG, hero_pool=['大力神', '雷诺']), 10_000_000 - 3, 2)
        seeds = []
        for _ in range(3):
            slot.reset()
            seeds.append(slot.env.seed)
        self.assertEqual(seeds, [9_999_997, 9_999_999, 1_000_000_001])
        saved = slot.command('save')
        self.assertEqual(saved['next_seed'], 10_000_003)
        other = Slot(dict(CONFIG, hero_pool=['大力神', '雷诺']), 0, 2)
        restored = other.command('load', saved)
        np.testing.assert_array_equal(restored['cards'], slot.env.observe()['cards'])
        self.assertEqual(other.env.seed, 1_000_000_001)


if __name__ == '__main__':
    unittest.main()
