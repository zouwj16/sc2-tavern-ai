"""Offline checks of the CUDA metadata contract; never imported by workers."""
import unittest
from pathlib import Path
import re

from sc2shop.gpu.tables import PLAYER_ALIASES, compile_tables, fnv1a
from sc2shop.native.rules import load_rules
from sc2shop.native.pool import CardPool


class TablesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = compile_tables()
        cls.rules = load_rules()

    def test_templates_and_pool_match_current_rules(self):
        t = self.tables
        expected = CardPool(self.rules, range(1, 13)).remaining
        self.assertEqual(t.arrays['templates'][:, 9].tolist(), expected)
        for id, template in self.rules.templates.items():
            count = template.data['lv_units']
            ids = [t.units[template.data['lv_unitType']['values'][str(i)]] for i in range(1, count + 1)]
            self.assertEqual(t.arrays['template_units'][id, :count].tolist(), ids)
            self.assertEqual(t.arrays['templates'][id, 7], count)

    def test_key_offsets_and_static_values(self):
        t = self.tables
        self.assertEqual(len({fnv1a(k) for k in t.players}), len(t.players))
        self.assertEqual(len({fnv1a(k) for k in t.positions}), len(t.positions))
        for key in PLAYER_ALIASES.values():
            self.assertEqual(t.arrays['player_defaults'][t.players[key]], self.rules.observation_defaults['player'][key])
        for name, id in t.units.items():
            self.assertEqual(t.arrays['unit_values'][id, 0], self.rules.economic_unit_values[name])
        self.assertLess(len(t.players), len(self.rules.observation_defaults['player']))

    def test_no_phantom_state(self):
        self.assertNotIn('phantom', self.tables.header)
        self.assertEqual(self.tables.arrays['template_units'].dtype.name, 'uint16')

    def test_ground_discount_and_gravity_support_are_independent(self):
        from sc2shop.gpu.score_tables import compile_score_tables
        scores = compile_score_tables(self.rules, self.tables.units)['score_units']
        for kind, discounted, anti_air in (('Liberator', False, True), ('LiberatorAG', False, False),
                               ('Battlecruiser', True, True), ('Battlecruiser2', True, True)):
            self.assertEqual(tuple(scores[self.tables.units[kind], 4:6]),
                             (int(discounted), int(anti_air)), kind)

    def test_device_literal_fields_have_offsets(self):
        # Catch a misspelled compile-time key here, not with device-side guards.
        root = Path(__file__).parents[1] / 'sc2shop' / 'gpu'
        for path in root.glob('*.cuh'):
            source = path.read_text(encoding='utf-8')
            for key in re.findall(r'p\(w,"([^"]+)"\)', source):
                self.assertIn(key, self.tables.players, (path.name, key))
            for key in re.findall(r'pos\(w,"([^"]+)"', source):
                self.assertIn(key, self.tables.positions, (path.name, key))


if __name__ == '__main__':
    unittest.main()
