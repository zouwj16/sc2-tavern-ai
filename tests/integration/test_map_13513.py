"""Version-specific regressions against the v1.3.5.13 changes retained by the current Galaxy rules."""
import hashlib
from pathlib import Path
import unittest

from sc2shop.native.events import grant_units
from sc2shop.native.rules import MAP_RAW_SHA256, MAP_VERSION
from sc2shop.rl.environment import TrainingEnv
from . import test_native_economy as economy_tests


class Map13513Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.oracle = TrainingEnv()

    def setUp(self):
        self.pair = economy_tests.NativeEconomyTests('runTest')
        self.pair.old = self.oracle
        self.pair.setUp()
        self.pair.initialize(17)

    def enter(self, template, slot, gold=False):
        self.pair.enter_fixture(template, slot)
        if gold:
            self.oracle._p('gv_cards_of_players')[slot]['lv_evolved'] = True
            self.pair.new.state.board[slot].gold = True

    def units(self, slot, kind, count):
        self.oracle.runtime.call('gf_AddUnitsToCard', 1, slot, kind, count, 1, False)
        grant_units(self.pair.new, slot, kind, count)

    def check(self):
        self.pair.compare_state()
        economy_tests.assert_observation(self, self.pair.new.observe(), self.oracle.observe())

    def test_map_lineage_and_all_templates_have_handlers(self):
        from sc2shop.native.events import HANDLERS
        self.assertEqual(MAP_VERSION, '1.3.5.16')
        source = self.oracle.root / 'extracted/MapScript.galaxy'
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), MAP_RAW_SHA256)
        self.assertEqual(len(self.pair.new.rules.templates), 178)
        self.assertEqual(set(HANDLERS), set(self.pair.new.rules.templates))

    def test_scorched_earth_display_burn_has_no_economy_or_rng_effect(self):
        r = self.oracle.runtime
        rng = r.host.rng.getstate()
        r.host.call('UnitCreate', 1, 'Pylon', 0, 1, (0.0, 0.0), 0.0)
        unit = r.host.call('UnitLastCreated')
        r.host.call('UnitSetHeight', unit, 0.1, 0.0)
        self.assertEqual(r.host.call('UnitGetHeight', unit), 0.1)
        r.call('gf_展示单位火烧动画', unit)
        self.assertEqual(r.host.call('UnitGetHeight', unit), 0.0)
        self.assertEqual(r.host.rng.getstate(), rng)
        self.assertTrue(unit['alive'])
        self.check()

    def test_gold_beacon_bulk_pylons_trigger_gold_shadow_guard_once(self):
        self.enter(48, 2, gold=True)
        self.enter(51, 4, gold=True)
        self.enter(56, 6)
        self.check()
        before = [(u.type, u.phantom) for u in self.pair.new.state.board[2].units]
        self.pair.step_pair(0)
        units = self.pair.new.state.board[2].units
        self.assertEqual(sum(u.type == 'VoidPylon' for u in units)
                         - sum(k == 'VoidPylon' for k, _ in before), 2)
        self.assertEqual(sum(u.type == 'DarkTemplarShakuras' for u in units)
                         - sum(k == 'DarkTemplarShakuras' for k, _ in before), 5)

    def test_power_center_sale_no_longer_warps_pylons(self):
        self.enter(47, 1)
        self.enter(64, 5)
        self.check()
        before = tuple((u.type, u.phantom) for u in self.pair.new.state.board[5].units)
        self.pair.step_pair(20)
        self.assertEqual(tuple((u.type, u.phantom) for u in self.pair.new.state.board[5].units), before)

    def test_last_frozen_good_unlocks_before_targeted_deployment(self):
        r = self.oracle.runtime
        for slot in range(1, 9):
            r.call('gf_清除指定商品', 1, slot, -1, 0, True)
            self.pair.new._clear_good(slot, return_to_pool=True)
        r.call('gf_设置商品模板', 1, 1, 47, 0)
        self.pair.new._set_good(1, 47)
        self.check()
        self.pair.step_pair(3)
        self.assertTrue(self.pair.new.state.player['gv_陈列商品被锁定'])
        self.pair.step_pair(4)
        self.assertFalse(self.pair.new.state.player['gv_陈列商品被锁定'])
        from sc2shop.native.state import Action
        deploy = self.pair.new.actions.index(Action('position', 1))
        self.assertTrue(self.pair.new.observe()['mask'][deploy])
        self.pair.step_pair(deploy)

    def test_fenix_converts_own_units_before_neighbors(self):
        for template, slot in ((47, 2), (57, 3), (47, 4)):
            self.enter(template, slot)
            self.units(slot, 'Zealot', 8)
        self.check()
        before = sum(u.type == 'Zealot' for u in self.pair.new.state.board[2].units)
        self.pair.step_pair(0)
        self.assertEqual(sum(u.type == 'Zealot' for u in self.pair.new.state.board[2].units), before)
        self.assertGreaterEqual(sum(u.type == 'ZealotAiur' for u in self.pair.new.state.board[3].units), 6)

    def test_purifier_capacity_preserves_uncollected_neighbor_elites(self):
        for starting_count in (199, 200):
            with self.subTest(starting_count=starting_count):
                self.pair.initialize(17)
                for slot in range(1, 7):
                    self.enter(60 if slot == 1 else 47, slot)
                self.units(2, 'ZealotAiur', 8)
                self.units(1, 'Pylon', starting_count-len(self.pair.new.state.board[1].units))
                self.check()
                self.assertEqual(len(self.pair.new.state.board[1].units), starting_count)
                before = sum(len(self.pair.new.state.board[i].units) for i in range(2, 7))
                self.pair.step_pair(0)
                self.assertEqual(len(self.pair.new.state.board[1].units), 200)
                after = sum(len(self.pair.new.state.board[i].units) for i in range(2, 7))
                self.assertEqual(before-after, 200-starting_count)

    def test_2030_waits_four_starts_then_is_taken_by_highest_card(self):
        self.enter(23, 1)
        self.units(1, 'Marine', 30)
        self.enter(94, 3)
        self.check()
        for _ in range(3):
            self.pair.step_pair(0)
            self.assertIsNotNone(self.pair.new.state.board[3])
        self.pair.step_pair(0)
        self.assertIsNone(self.pair.new.state.board[3])
        self.assertTrue(any(u.type == 'MarineWarfield2' for u in self.pair.new.state.board[1].units))

    def test_scorched_earth_accept_decline_and_gold_neighbors(self):
        for gold in (False, True):
            for accept in (False, True):
                with self.subTest(gold=gold, accept=accept):
                    self.pair.initialize(17)
                    self.enter(23, 2)
                    self.enter(128, 3, gold=gold)
                    self.enter(47, 4)
                    for slot, template in ((8, 23), (9, 23), (10, 160)):
                        self.oracle.runtime.call('gf_设置商品模板', 1, slot, template, 0)
                        self.pair.new._set_good(slot, template)
                    self.check()
                    self.pair.step_pair(22)
                    self.pair.step_pair(95 if accept else 96)
                    self.assertEqual(self.pair.new.state.board[2] is None, gold and accept)
                    self.assertEqual(self.pair.new.state.shop[9] == 0, accept)
                    self.assertEqual(self.pair.new.state.shop[10], 160)

    def test_dehaka_four_distinct_primal_choices_and_repeated_rounds(self):
        self.pair.initialize(0)
        self.enter(108, 3)
        for _ in range(3):
            self.pair.step_pair(0)
            rows = self.pair.new.state.choices[0].rows
            self.assertEqual(len(rows), 4)
            self.assertEqual(len({row.value for row in rows}), 4)
            self.assertTrue(all(self.pair.new.rules.templates[row.value].subtype == 2
                                and 1 <= self.pair.new.rules.templates[row.value].tier <= 4 for row in rows))
            self.pair.step_pair(95)


if __name__ == '__main__':
    unittest.main()
