import unittest
from unittest.mock import patch

from sc2shop.rl.native_environment import NativeTrainingEnv
from sc2shop.native.state import Unit
from sc2shop.native.zeratul_shield import coverage, shield_bonus
from sc2shop.native.hero24_rewards import metadata


class ZeratulShieldTests(unittest.TestCase):
    def setUp(self):
        self.env = NativeTrainingEnv(observation_encoding='structured-v2')
        self.env.reset(17)
        for slot in (1, 2):
            self.env._enter_card(2, slot)
        self.source, self.target = self.env.state.board[1:3]
        self.target.units = [Unit('Zealot'), Unit('Marine'), Unit('Zergling')]
        self.source.units = []

    def sources(self, count):
        self.source.units = [Unit('ZeratulVoidAiur01') for _ in range(count)]

    def test_coverage_and_shield_grow_together(self):
        # The amount follows the production log formula (shield_melee), whose
        # values also carry the board-wide melee/gravity discount. Growth is
        # therefore checked only while the source count changes, not after the
        # coverage cap; at the cap the scene composition may lower the amount.
        previous = None
        for n, expected in ((0, 0), (1, .5), (2, .75), (3, 1)):
            self.sources(n)
            self.assertEqual(coverage(self.env), expected)
            bonus = shield_bonus(self.env, self.target)
            if n == 0: self.assertEqual(bonus, 0)
            else: self.assertGreater(bonus, 0)
            if previous is not None: self.assertGreater(bonus, previous)
            previous = bonus
        self.sources(9)
        self.assertEqual(coverage(self.env), 1)
        self.assertGreater(shield_bonus(self.env, self.target), 0)

    def test_phantoms_and_caster_self(self):
        self.sources(1)
        self.source.units[0].phantom = True
        self.assertEqual(coverage(self.env), 0)
        self.source.units[0].phantom = False
        self.target.units = [Unit('Zealot')]
        self.target.units[0].phantom = True
        self.assertEqual(shield_bonus(self.env, self.target), 0)
        self.assertGreater(shield_bonus(self.env, self.source), 0)

    def test_independent_of_card_upgrades(self):
        self.sources(1)
        before = shield_bonus(self.env, self.target)
        self.target.upgrades = [4, 12, 13, 19, 28]
        self.assertEqual(shield_bonus(self.env, self.target), before)

    def test_cache_lifetime_and_removed_source(self):
        self.sources(1)
        self.env._score_context = {}
        self.assertEqual(coverage(self.env), .5)
        self.assertEqual(self.env._score_context['zeratul_coverage'], .5)
        self.env._score_context = None
        self.sources(2)
        self.assertEqual(coverage(self.env), .75)
        self.env.state.board[1] = None
        self.assertEqual(shield_bonus(self.env, self.target), 0)

    def test_reward_integration(self):
        self.sources(1)
        self.assertEqual(metadata()['Marine']['zeratul_shield_target'], False)
        self.assertEqual(metadata()['Ultralisk2']['battle'], 'Ultralisk')
        expected = sum(shield_bonus(self.env, c) for c in (self.source, self.target))
        actual = self.env.power()
        with patch('sc2shop.native.zeratul_shield.shield_bonus', return_value=0):
            self.assertAlmostEqual(actual - self.env.power(), expected)
        self.assertIsNone(self.env._score_context)

    def test_race_weights_do_not_leak_into_observations(self):
        from sc2shop.native.race_power import weighted_values
        self.sources(1)
        neutral = self.env.observe()
        self.target.units = [Unit('Zealot')]
        full_bonus = shield_bonus(self.env, self.target)
        self.target.units += [Unit('Marine'), Unit('Zergling')]
        self.env.power_unit_values = weighted_values((1., .5, 1., 1., 1., 1.))
        for key, value in self.env.observe().items():
            for a, b in zip(value, neutral[key]) if key == 'sequences' else [(value, neutral[key])]:
                self.assertTrue((a == b).all(), key)
        self.target.units = [Unit('Zealot')]
        self.assertAlmostEqual(shield_bonus(self.env, self.target), full_bonus * .5)

    def test_kerrigan_uses_sacrifice_health(self):
        from sc2shop.native.kerrigan_power import unit_power
        self.sources(1)
        self.target.units = [Unit('KerriganChar')]
        self.env.state.positions['gv_献祭生命值'][2] = 6000
        stats = self.env.rules.economy['units']['KerriganChar']
        health = stats['life_max'] + 6000
        expected = (unit_power(self.env, 'KerriganChar', health) * 25 / (health + stats['shields_max'])
                    if metadata()['KerriganChar']['zeratul_shield_target'] else 0)
        self.assertAlmostEqual(shield_bonus(self.env, self.target), expected)

    def test_off_board_target(self):
        self.sources(1)
        self.env.state.board[2] = None
        self.assertEqual(shield_bonus(self.env, self.target), 0)


if __name__ == '__main__':
    unittest.main()
