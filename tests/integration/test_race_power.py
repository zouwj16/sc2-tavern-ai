"""Race reward coefficients must not change unit economy or game state."""
import unittest
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

from sc2shop.native.environment import NativeEconomy
from sc2shop.native.state import Action, Card, Unit
from sc2shop.native.hero_combat import bonus
from sc2shop.native.race_power import normalize, RACES, unit_races


class RacePowerTests(unittest.TestCase):
    def env(self, coefficients=None, hero=''):
        env = NativeEconomy(race_power_coefficients=coefficients, hero=hero)
        env.reset(17)
        card = Card.from_template(env.rules.templates[2])
        # Card artwork/race intentionally disagrees with some contained units.
        card.units = [Unit('Zealot'), Unit('Marine'), Unit('Zergling'), Unit('Zealot', phantom=True)]
        card.upgrades = []
        card.location = 1
        env.state.board[1] = card
        return env, card

    def test_identity_preserves_values_snapshot_and_exact_score(self):
        a, ca = self.env()
        b, cb = self.env(dict.fromkeys(RACES, 1.0))
        self.assertIs(a.power_unit_values, a.rules.reward_unit_values)
        self.assertIs(a.power_unit_values, b.power_unit_values)
        # Ground-only value is 125/175; its multiplier is 1-.3*125/175.
        expected = 125 * (1-.3*125/175) + 50
        self.assertAlmostEqual(a.card_power(ca), expected)
        self.assertEqual(b.card_power(cb), a.card_power(ca))
        b.set_state(a.get_state())
        self.assertEqual(a._configuration, b._configuration)

    def test_mixed_card_and_economic_values(self):
        env, card = self.env({'protoss': .5})
        values = env.rules.reward_unit_values
        ground = .5 * values['Zealot'] + values['Zergling']
        expected = ground * (1-.3*125/175) + values['Marine']
        self.assertEqual(env.card_power(card), expected)
        self.assertEqual(card.power(env.rules, frozenset()), sum(values[u] for u in ('Zealot', 'Marine', 'Zergling')))
        plain, _ = self.env()
        self.assertIs(env.rules, plain.rules)
        self.assertEqual(env.rules.unit_value('Zealot'), plain.rules.unit_value('Zealot'))
        card.upgrades = [1, 1]
        self.assertAlmostEqual(env.card_power(card, 123), expected * (1+123/125) * 1.2)

    def test_hero_bonus_is_weighted_once(self):
        for hero in ('锻炉', '蟑螂', '护盾电池'):
            with self.subTest(hero=hero):
                full, card = self.env(hero=hero)
                half, weighted = self.env({'protoss': .5}, hero=hero)
                full.state.hero_state['forge_points'] = half.state.hero_state['forge_points'] = 45
                card.units = weighted.units = [Unit('Zealot')]
                card.upgrades = weighted.upgrades = [1]
                self.assertAlmostEqual(half.card_power(weighted), full.card_power(card) * .5)
                self.assertAlmostEqual(bonus(half, weighted), bonus(full, card) * .5)

    def test_zero_and_config_isolation(self):
        zero, card = self.env({'protoss': 0})
        card.units = [Unit('Zealot')]
        self.assertEqual(zero.card_power(card), 0)
        half, _ = self.env({'protoss': .5})
        half2, _ = self.env({'protoss': .5})
        self.assertIs(half.power_unit_values, half2.power_unit_values)
        with self.assertRaises(ValueError):
            half.set_state(zero.get_state())
        with self.assertRaises(TypeError):
            half.power_unit_values['Zealot'] = 1

    def test_hot_path_does_not_resolve_races(self):
        env, card = self.env({'protoss': .5}, hero='锻炉')
        with patch('sc2shop.native.race_power.unit_races', side_effect=AssertionError('hot path race lookup')):
            self.assertGreater(env.card_power(card), 0)

    def test_validation_and_complete_metadata(self):
        for value in ({'protoss': -1}, {'protoss': float('nan')}, {'protoss': float('inf')},
                      {'protoss': True}, {'protoss': '0.5'}, {'protos': .5}, [], 0):
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize(value)
        env, _ = self.env()
        self.assertEqual(set(unit_races()), set(env.rules.units))
        self.assertEqual([unit_races()[u] for u in ('Zealot', 'Marine', 'Zergling')], ['protoss', 'terran', 'zerg'])

    def test_training_config_keeps_raw_public_and_weighted_values_separate(self):
        from sc2shop.rl.config import DEFAULTS, env_config
        from sc2shop.rl.backends import make_environment
        c = dict(DEFAULTS, race_power_coefficients={'protoss': .5})
        env = make_environment(env_config(c))
        self.assertEqual(env.power_unit_values['Zealot'], env.rules.unit_value('Zealot') * .5)
        self.assertEqual(env.public_unit_values['Zealot'], env.rules.unit_value('Zealot'))

    def test_round_scores_and_shaping_use_coefficients(self):
        full, a = self.env()
        half, b = self.env({'protoss': .5})
        for card in (a, b):
            card.units = [Unit('Zealot')]
            card.rules = ()
        for _ in range(15):
            _, reward_full, done_full, _, _ = full.step(Action('end_turn'))
            _, reward_half, done_half, _, _ = half.step(Action('end_turn'))
            self.assertEqual(done_full, done_half)
            self.assertAlmostEqual(reward_half, .5 * reward_full)
        self.assertAlmostEqual(half.objective(), .5 * full.objective())
        self.assertEqual(half.state.round_scores, {k: .5*v for k,v in full.state.round_scores.items()})


if __name__ == '__main__':
    unittest.main()
