import unittest
from unittest.mock import patch

from types import SimpleNamespace

from sc2shop.native.rules import load_rules
from sc2shop.native.state import Card, Unit
from sc2shop.rl.power_scoring import card_power


class ShrinkBeamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = load_rules()

    def card(self, units, upgrades=()):
        return Card(1, 'test', 1, 1, 0, 0, [Unit(u) for u in units],
                    list(upgrades), '')

    def env(self, board, *, upgrade_36=True, positions=None):
        active = set(range(1, 41))
        if not upgrade_36:
            active.discard(36)
        return SimpleNamespace(
            rules=self.rules,
            state=SimpleNamespace(hero='', board=board, positions=positions or {}),
            attribute_upgrades=frozenset(active),
            power_unit_values=self.rules.reward_unit_values,
            public_unit_values=self.rules.reward_unit_values,
            live_reward_parameters={},
            power_auras_v8=False,
            power_scoring_v7=True,
        )

    def test_size_applies_to_melee_and_range_only_to_ranged(self):
        marine = self.card(['Marine'])
        boosted_marine = self.card(['Marine'], [36])
        zealot = self.card(['Zealot'])
        boosted_zealot = self.card(['Zealot'], [36])
        base_marine = card_power(self.env([None, marine]), marine)
        base_zealot = card_power(self.env([None, zealot]), zealot)
        self.assertAlmostEqual(card_power(self.env([None, boosted_marine]), boosted_marine), base_marine * 1.15)
        self.assertAlmostEqual(card_power(self.env([None, boosted_zealot]), boosted_zealot), base_zealot * 1.05)

    def test_stacks_and_mixed_card(self):
        plain = self.card(['Marine'])
        one = self.card(['Marine'], [36])
        two = self.card(['Marine'], [36, 36])
        mixed = self.card(['Marine', 'Zealot'], [36])
        plain_mixed = self.card(['Marine', 'Zealot'])
        base = card_power(self.env([None, plain]), plain)
        self.assertAlmostEqual(card_power(self.env([None, one]), one), base * 1.15)
        self.assertAlmostEqual(card_power(self.env([None, two]), two), base * 1.30)
        base_mixed = card_power(self.env([None, plain_mixed]), plain_mixed)
        boosted_mixed = card_power(self.env([None, mixed]), mixed)
        self.assertGreater(boosted_mixed, base_mixed)
        self.assertLess(boosted_mixed, base_mixed * 1.15)

    def test_disabling_upgrade_36_removes_the_bonus(self):
        marine = self.card(['Marine'])
        boosted = self.card(['Marine'], [36])
        base = card_power(self.env([None, marine], upgrade_36=False), marine)
        self.assertAlmostEqual(card_power(self.env([None, boosted], upgrade_36=False), boosted), base)

    def test_kerrigan_range_reward_uses_dynamic_health(self):
        plain = self.card(['KerriganGhostLab'])
        boosted = self.card(['KerriganGhostLab'], [36])
        positions = {'gv_献祭生命值': [0, 12000]}
        base = card_power(self.env([None, plain], positions=positions), plain)
        self.assertAlmostEqual(base, 8500.5)
        self.assertAlmostEqual(
            card_power(self.env([None, boosted], positions=positions), boosted),
            base + 1275.075)

    def test_no_upgrade_does_not_compute_a_weighted_range_bonus(self):
        marine = self.card(['Marine'])
        with patch('sc2shop.native.buff_rewards.weighted', side_effect=AssertionError('unused range score')):
            card_power(self.env([None, marine]), marine)

    def test_empire_elite_hellbat_keeps_only_non_range_effects(self):
        from sc2shop.native.scoring import undiscounted_card_power
        for v7 in (False, True):
            for upgrade, multiplier in ((11, 1.05), (22, 1.), (36, 1.05), (40, 1.125)):
                with self.subTest(v7=v7, upgrade=upgrade):
                    plain = self.card(['HellionTank2'])
                    boosted = self.card(['HellionTank2'], [upgrade])
                    env = self.env([None, plain])
                    env.power_scoring_v7 = v7
                    base = undiscounted_card_power(env, plain)
                    env.state.board[1] = boosted
                    self.assertAlmostEqual(undiscounted_card_power(env, boosted), base * multiplier)

    def test_empire_elite_mixed_card_does_not_remove_marine_range(self):
        from sc2shop.native.scoring import context_for
        card = self.card(['HellionTank2', 'Marine'], [11])
        env = self.env([None, card])
        values = context_for(env).unit_values
        self.assertAlmostEqual(card_power(env, card),
                               values['HellionTank2'] * 1.05 + values['Marine'] * 1.15)

    def test_empire_elite_hot_coefficient_scales_non_range_part(self):
        from sc2shop.native.scoring import context_for
        card = self.card(['HellionTank2'], [11])
        env = self.env([None, card])
        env.live_rules_active = {'revision': 'hot-range-11', 'buff_coefficients': {'11': {'default': .3}}}
        values = context_for(env).unit_values
        self.assertAlmostEqual(card_power(env, card), values['HellionTank2'] * 1.1)


if __name__ == '__main__':
    unittest.main()
