"""Regression coverage for empty warp receivers and unchanged valid draws."""
import unittest

from sc2shop import Action, ShopEnv
from sc2shop.galaxy import UnsupportedNative


class WarpTargetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = ShopEnv(max_rounds=15)
        cls.env.reset(seed=7)
        cls.initial = cls.env.get_state()

    def setUp(self):
        self.env.set_state(self.initial)

    def enter(self, template, slot):
        self.env.runtime.call('gf_EnterACardToABlankPosition', 1, template, slot, True)

    def target(self):
        r = self.env.runtime
        key = r.call('gf_作用位置', r.get('ge_作用位置A_折跃的位置'),
                     r.get('ge_作用位置B_神族'), -1, -1)
        return r.call('gf_SearchForCertainCard2', 1, 1, key, False)

    def test_empty_target_does_not_consume_randomness(self):
        rng = self.env.runtime.host.rng
        before = rng.getstate()
        self.assertEqual(self.target(), '')
        self.assertEqual(rng.getstate(), before)
        # Do not paper over unrelated reversed-range bugs in the native.
        with self.assertRaises(UnsupportedNative):
            self.env.runtime.host.call('RandomInt', 1, 0)

    def test_sell_last_dragoon_and_continue_round(self):
        self.enter(50, 1)
        before = self.env.observe()
        after = self.env.step(Action('sell', 1))[0]
        self.assertFalse(any(after['board']))
        self.assertEqual(after['minerals'], before['minerals'] + 1)
        self.assertEqual(self.env.step(Action('end_turn'))[0]['round'], 2)

    def test_sell_does_not_warp_to_non_protoss(self):
        self.enter(50, 1)
        self.enter(1, 2)
        before = self.env.observe()
        after = self.env.step(Action('sell', 1))[0]
        self.assertIsNone(after['board'][0])
        self.assertEqual(after['board'][1]['units'], before['board'][1]['units'])
        self.assertEqual(after['minerals'], before['minerals'] + 1)

    def test_sell_with_receiver_keeps_warp_reward(self):
        self.enter(50, 1)
        self.enter(45, 2)
        before = self.env.observe()
        # The sale reward is one Dragoon per Part, not per existing Dragoon.
        expected = before['board'][0]['units'].get('Part', 0)
        self.assertGreater(expected, 0)
        after = self.env.step(Action('sell', 1))[0]
        self.assertIsNone(after['board'][0])
        self.assertEqual(after['board'][1]['units'].get('Dragoon', 0) -
                         before['board'][1]['units'].get('Dragoon', 0), expected)

    def test_valid_candidates_match_original_source_and_rng(self):
        self.enter(50, 2)
        self.enter(49, 3)
        r = self.env.runtime
        name = r.name('gf_SearchForCertainCard2')
        patched = r.vm.body_overrides[name]
        for seed in range(12):
            r.host.rng.seed(seed)
            actual = self.target()
            actual_rng = r.host.rng.getstate()
            r.host.rng.seed(seed)
            del r.vm.body_overrides[name]
            try:
                expected = self.target()
            finally:
                r.vm.body_overrides[name] = patched
            self.assertEqual(actual, expected)
            self.assertIn(actual, ('2', '3'))
            self.assertEqual(actual_rng, r.host.rng.getstate())

    def test_reset_reinstalls_guard_without_mutating_shared_source(self):
        program = self.env.runtime.program
        before = list(program.functions[self.env.runtime.name('gf_SearchForCertainCard2')][2])
        self.env.reset(seed=7)
        self.assertIs(self.env.runtime.program, program)
        self.assertEqual(self.target(), '')
        self.assertEqual(before, program.functions[self.env.runtime.name('gf_SearchForCertainCard2')][2])
        # reset replaces the snapshot owner used by the remaining test fixtures.
        type(self).initial = self.env.get_state()
