"""Compare handwritten pool behavior with the preserved experimental oracle.

These tests establish simulator equivalence, not SC2 engine equivalence.
"""
import random
import unittest

from sc2shop.native import CardPool, default_packs, load_rules
from sc2shop.rl.environment import TrainingEnv


def oracle_pool(runtime):
    counts = runtime.get('gv_卡池每个板块的数量')
    entries = runtime.get('gv_卡池')
    return tuple(tuple(entries[b][i] for i in range(1, counts[b] + 1)) for b in range(24))


class NativePoolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.oracle = TrainingEnv()
        cls.rules = load_rules()

    def assert_pool(self, pool, rng):
        runtime = self.oracle.runtime
        self.assertEqual(tuple(tuple(b) for b in pool.buckets), oracle_pool(runtime))
        old_counts = runtime.get('gv_卡牌模板卡池剩余数量')
        self.assertEqual(pool.remaining, [old_counts[i] for i in range(len(pool.remaining))])
        self.assertEqual(rng.getstate(), runtime.host.rng.getstate())

    def initialize(self, seed):
        self.oracle.reset(seed)
        pool = CardPool(self.rules, default_packs(seed))
        rng = random.Random(seed)
        expected_shop = self.oracle._p('gv_card_templates_of_players_in_shop')
        for slot in range(1, 4):
            self.assertEqual(pool.draw(rng, 1), expected_shop[slot])
        self.assert_pool(pool, rng)
        return pool, rng

    def test_seeded_initialization_draw_and_return(self):
        for seed in (0, 1, 2, 7, 17, 29, 41, 101, 999, 20261010):
            with self.subTest(seed=seed):
                pool, rng = self.initialize(seed)
                runtime = self.oracle.runtime
                for index in range(40):
                    tier = (0, 1, 3, 6, -2, -5)[index % 6]
                    races = tuple((index + r) % 3 != 0 for r in range(4))
                    actual = pool.draw(rng, tier, races)
                    expected = runtime.call('gf_抽取卡牌', tier, *races)
                    self.assertEqual(actual, expected)
                    self.assert_pool(pool, rng)
                    if index % 2 and actual:
                        pool.return_card(actual)
                        runtime.call('gf_卡池补充1张卡', actual)
                        self.assert_pool(pool, rng)

    def test_discover_shuffle_filter_and_removal_order(self):
        pool, rng = self.initialize(124)
        runtime = self.oracle.runtime
        configurations = ((False, -1, 2, 2, 0, 0, 0),
                          (False, 1, -1, 4, 0, 0, 23),
                          (True, 0, 1, 6, 0, 1, 0),
                          (False, -1, 7, 7, 0, 0, 0))
        for repeats, race, minimum, maximum, subtype, tag, excluded in configurations:
            with self.subTest(race=race, minimum=minimum, tag=tag):
                actual = pool.prepare_discover(rng, repeats=repeats, race=race,
                                              minimum=minimum, maximum=maximum,
                                              subtype=subtype, tag=tag, excluded=excluded)
                runtime.call('gf_抽取多张卡牌初始化', repeats, race, minimum,
                             maximum, subtype, tag, '', excluded)
                count = runtime.get('gv_抽取多张卡牌找到的数量')
                candidates = runtime.get('gv_抽取多张卡牌找到的卡牌模板')
                self.assertEqual(actual, tuple(candidates[i] for i in range(1, count + 1)))
                self.assert_pool(pool, rng)
                for index in range(1, count + 2):
                    self.assertEqual(pool.take_discover(index),
                                     runtime.call('gf_抽取多张卡牌获得卡牌', index))
                    self.assert_pool(pool, rng)

    def test_no_rng_for_empty_draw_and_snapshot_restores_bucket_order(self):
        pool, rng = self.initialize(31)
        saved, rng_state = pool.snapshot(), rng.getstate()
        self.assertEqual(pool.draw(rng, 1, (False,) * 4), 0)
        self.assertEqual(rng.getstate(), rng_state)
        expected = [pool.draw(rng, 6) for _ in range(35)]
        pool.restore(saved)
        rng.setstate(rng_state)
        self.assertEqual([pool.draw(rng, 6) for _ in range(35)], expected)

    def test_return_from_disabled_pack_and_non_pool_exclusions(self):
        pool, rng = self.initialize(17)
        runtime = self.oracle.runtime
        disabled = next(t.id for t in self.rules.templates.values()
                        if t.pack not in pool.packs and t.identity not in (2, 3, 4) and 1 <= t.tier <= 6)
        for template_id in (disabled, 0, -1, 87, 138, 152, 161):
            pool.return_card(template_id)
            runtime.call('gf_卡池补充1张卡', template_id)
            self.assert_pool(pool, rng)
