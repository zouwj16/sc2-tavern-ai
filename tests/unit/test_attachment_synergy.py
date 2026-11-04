import unittest
from unittest.mock import patch

from types import SimpleNamespace

import sc2shop.native.scoring as scoring
from sc2shop.native.rules import load_rules
from sc2shop.native.state import Card, Unit
from sc2shop.rl.power_scoring import card_power


class AttachmentSynergyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = load_rules()

    def card(self, units, upgrades=()):
        return Card(1, 'test', 1, 1, 0, 0, [Unit(u) for u in units],
                    list(upgrades), '')

    def env(self, board, *, upgrade_14=True):
        active = set(range(1, 41))
        if not upgrade_14:
            active.discard(14)
        return SimpleNamespace(
            rules=self.rules,
            state=SimpleNamespace(hero='', board=board, positions={}),
            attribute_upgrades=frozenset(active),
            power_unit_values=self.rules.reward_unit_values,
            public_unit_values=self.rules.reward_unit_values,
            live_reward_parameters={},
            power_auras_v8=False,
            power_scoring_v7=True,
        )

    def test_reactor_stacks_and_non_addon_is_unchanged(self):
        plain = self.card(['Marine'])
        addon = self.card(['Marine', 'Reactor'])
        upgraded = self.card(['Marine', 'Reactor'], [14])
        two = self.card(['Marine', 'Reactor'], [14])
        base = card_power(self.env([None, addon]), addon)
        self.assertAlmostEqual(card_power(self.env([None, plain], upgrade_14=False), plain), base)
        self.assertAlmostEqual(card_power(self.env([None, upgraded, addon]), addon), base * 1.075)
        self.assertAlmostEqual(card_power(self.env([None, upgraded, two, addon]), addon), base * 1.15)
        self.assertAlmostEqual(card_power(self.env([None, upgraded, two, two, addon]), addon), base * 1.15)
        non_addon = self.card(['Marine'], [14])
        self.assertAlmostEqual(card_power(self.env([None, non_addon]), non_addon), base)

    def test_techlab_and_techreactor_share_one_counter(self):
        addon = self.card(['Marine', 'TechReactor'])
        upgraded = self.card(['Marine', 'TechLab'], [14])
        base = card_power(self.env([None, addon]), addon)
        self.assertAlmostEqual(card_power(self.env([None, upgraded, addon]), addon), base * 1.075)

    def test_disabling_upgrade_14_removes_the_bonus(self):
        addon = self.card(['Marine', 'Reactor'])
        upgraded = self.card(['Marine', 'Reactor'], [14])
        base = card_power(self.env([None, addon], upgrade_14=False), addon)
        self.assertAlmostEqual(card_power(self.env([None, upgraded, addon], upgrade_14=False), addon), base)

    def test_no_upgraded_addon_does_not_scan_units(self):
        marine = self.card(['Marine'])
        with patch.object(scoring, '_addon_kinds', side_effect=AssertionError('addon scan used')):
            card_power(self.env([None, marine]), marine)


if __name__ == '__main__':
    unittest.main()
