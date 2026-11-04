"""Source-derived boundary fixtures for the eight second-cohort heroes."""
import unittest
from collections import Counter
import numpy as np
from pathlib import Path
from unittest.mock import patch

from sc2shop.rl.native_environment import NativeTrainingEnv
from sc2shop.native.state import Action, Unit, InvalidAction
from sc2shop.native.heroes import NAMES, IDS
from sc2shop.native.heroes_second import MENGSK_CONVERSIONS, NAMES as SECOND_COHORT
from sc2shop.native.hero24_rewards import metadata, tank_range, tank_unit_bonus
from sc2shop.native.mechanics import hatch, hatch_bulk, hatch_egg


class SecondHeroTests(unittest.TestCase):
    def env(self, hero, **kwargs):
        e = NativeTrainingEnv(hero=hero, observation_encoding='structured-v2', **kwargs)
        e.reset(17)
        return e

    def card(self, e, slot=1, template=2, units=('Marine',)):
        e._enter_card(template, slot)
        c = e.state.board[slot]
        c.units = [Unit(u) for u in units]
        return c

    def drain(self, e):
        for _ in range(60):
            if not e._pending():
                return
            e.step(e.legal_actions()[0])
        self.fail('Selection did not terminate')

    def test_identity_and_schema(self):
        self.assertEqual(tuple(NAMES[16:24]), SECOND_COHORT)
        self.assertEqual([IDS[n] for n in NAMES[:16]], list(range(1, 17)))
        e = self.env('蒙斯克')
        self.assertEqual(len(e.actions), 88)
        self.assertIn('mengsk_cost', e.schema['hero_features'])
        self.assertEqual(e.state.hero_state['mengsk_cost'], 8)

    def test_mengsk_priority_real_eligibility_phantom_preservation_and_repeat(self):
        e = self.env('蒙斯克')
        c = self.card(e, units=('Marauder', 'ThorAP2', 'Battlecruiser2', 'Battlecruiser2'))
        e.change_minerals(30)
        e.step(Action('hero_skill'))
        self.assertEqual([u.type for u in c.units], ['Marauder', 'ThorAP2', 'MengskBC2', 'Battlecruiser2'])
        self.assertIn(Action('hero_skill'), e.legal_actions())
        e.step(Action('hero_skill'))
        self.assertEqual(Counter(u.type for u in c.units)['MengskBC2'], 2)
        c.units = [Unit('Battlecruiser2', True)]
        self.assertNotIn(Action('hero_skill'), e.legal_actions())
        c.units.append(Unit('Battlecruiser2'))
        e.step(Action('hero_skill'))
        self.assertEqual((c.units[0].type, c.units[0].phantom), ('MengskBC2', True))
        self.assertEqual(c.units[1].type, 'Battlecruiser2')
        for original, replacement in MENGSK_CONVERSIONS:
            c.units = [Unit(original)]
            e.change_minerals(8)
            e.step(Action('hero_skill'))
            self.assertEqual(c.units[0].type, replacement)

    def test_mengsk_end_order_and_snapshot_discovery(self):
        e = self.env('蒙斯克')
        for cost in (5, 2, 0):
            e.step(Action('end_turn'))
            self.assertEqual(e.state.hero_state['mengsk_cost'], cost)
            self.assertFalse(e.state.choices)
        e.step(Action('end_turn'))
        self.assertEqual(e.state.hero_state['mengsk_cost'], 5)
        choice = e.state.choices[0]
        self.assertEqual(len(choice.rows), 4)
        self.assertTrue(all(e.rules.templates[o.value].race == 1 for o in choice.rows))
        saved = e.get_state()
        first = e.step(Action('choose', 1))
        e.set_state(saved)
        second = e.step(Action('choose', 1))
        self.assertEqual(first[1:4], second[1:4])
        np.testing.assert_array_equal(first[0]['cards'], second[0]['cards'])

    def test_zealot_sale_and_combat_reward(self):
        e = self.env('狂热者')
        c = self.card(e)
        self.assertAlmostEqual(e.card_power(c), 57.5)
        c.upgrades = [12]
        gas = e.state.player['gv_玩家的瓦斯数']
        e.step(Action('sell', 1))
        self.assertEqual(e.state.player['gv_玩家的瓦斯数'], gas + 1)
        self.assertNotIn(Action('hero_skill'), e.legal_actions())

    def test_cyclone_typed_choices_shop_filter_and_reselection(self):
        e = self.env('飓风')
        old_shop = list(e.state.shop)
        e.step(Action('hero_skill'))
        obs = e.observe()
        self.assertEqual([o.value for o in e.state.choices[0].rows], [0, 1, 2, 3])
        tokens = [e.encoder.option_sequence(e.state, e.state.choices[0], o) for o in e.state.choices[0].rows]
        self.assertEqual(len({str(t) for t in tokens}), 4)
        e.step(Action('choose', 1))  # Exclude Terran without refreshing existing goods.
        self.assertEqual(old_shop, e.state.shop)
        e.change_minerals(10)
        e.step(Action('refresh'))
        self.assertTrue(all(e.rules.templates[t].race != 0 for t in e.state.shop[1:9] if t))
        e.step(Action('hero_skill'))
        self.assertEqual([o.value for o in e.state.choices[0].rows], [1, 2, 3])
        self.assertNotIn(Action('choice_button'), e.legal_actions())
        with self.assertRaises(InvalidAction):
            e.step(Action('choice_button'))
        e.step(Action('choose', 1))
        self.assertEqual(e.state.hero_state['excluded_race'], 2)
        saved = e.get_state()
        e.set_state(saved)
        self.assertEqual(e.state.hero_state['excluded_race'], 2)
        self.assertNotIn(Action('hero_skill'), e.legal_actions())

    def test_cyclone_guard_survives_pending_restore_and_non_deal_actions(self):
        e = self.env('飓风')
        e.step(Action('hero_skill'))
        pending = e.replay_state()
        e.restore_replay(pending)
        self.assertTrue(all(a.kind == 'choose' for a in e.legal_actions()))
        e.step(Action('choose', 1))
        with self.assertRaises(InvalidAction):
            e.step(Action('hero_skill'))
        e.change_minerals(20)
        e.step(Action('upgrade_tavern'))
        self.assertNotIn(Action('hero_skill'), e.legal_actions())
        e.state.player['gv_阻止补充卡牌'] = True
        e.step(Action('refresh'))
        self.assertNotIn(Action('hero_skill'), e.legal_actions())
        e.state.player['gv_阻止补充卡牌'] = False
        e.step(Action('refresh'))
        self.assertIn(Action('hero_skill'), e.legal_actions())

    def test_cyclone_locked_full_shop_does_not_rearm_but_refill_does(self):
        e = self.env('飓风')
        e.step(Action('hero_skill')); e.step(Action('choose', 1))
        e.step(Action('freeze')); e.step(Action('end_turn'))
        self.assertNotIn(Action('hero_skill'), e.legal_actions())
        # A locked shop that actually fills an empty slot consumes the filter.
        e.step(Action('buy', 1))
        self.drain(e)
        e.step(Action('freeze')); e.step(Action('end_turn'))
        self.assertIn(Action('hero_skill'), e.legal_actions())

    def test_cyclone_unlocked_next_round_rearms_without_changing_filter(self):
        e = self.env('飓风')
        e.step(Action('hero_skill')); e.step(Action('choose', 3))
        e.step(Action('end_turn'))
        self.assertEqual(e.state.hero_state['excluded_race'], 3)
        self.assertIn(Action('hero_skill'), e.legal_actions())
        self.assertTrue(all(e.rules.templates[t].race != 2 for t in e.state.shop[1:9] if t))

    def test_cyclone_triple_uses_card_race_even_when_shop_excludes_it(self):
        e = self.env('飓风')
        a = self.card(e, 1)
        self.card(e, 2)
        e.state.hero_state['excluded_race'] = a.race + 1
        e._triple(2)
        self.assertTrue(all(e.rules.templates[o.value].race == a.race for o in e.state.choices[0].rows if o.kind == 1))
        self.assertEqual(sum(o.kind == 1 for o in e.state.choices[0].rows), 3)
        self.assertEqual(sum(o.kind == 4 for o in e.state.choices[0].rows), 1)

    def test_adept_third_purchase_once_then_triple_rearms(self):
        e = self.env('使徒')
        e.change_minerals(30)
        for price in (3, 3, 1, 3):
            e._set_good(1, 2)
            before = e.state.player['gv_玩家的晶体矿数']
            e.step(Action('reserve', 1))
            self.assertEqual(before - e.state.player['gv_玩家的晶体矿数'], price)
        self.card(e, 1)
        self.card(e, 2)
        e._set_good(1, 2)
        charge = e.state.hero_state['adept_charge']
        e.step(Action('buy', 1))
        self.assertEqual(e.state.hero_state['adept_charge'], charge)
        self.assertEqual(e.state.hero_state['adept_ready'], 1)
        self.drain(e)
        e.step(Action('end_turn'))
        self.assertEqual(e.state.hero_state['adept_ready'], 0)

    def test_marine_tier_boundary_pool_consumption_and_usage(self):
        for tier, count in ((1, 2), (3, 2), (4, 3), (6, 3)):
            e = self.env('陆战队员')
            e.state.player['gv_玩家的酒馆等级'] = tier
            before = sum(e.pool.remaining)
            e.step(Action('hero_skill'))
            self.assertEqual(before - sum(e.pool.remaining), count)
            self.assertEqual(len(e.state.choices[0].rows), count)
            self.assertTrue(all(e.rules.templates[o.value].tier == max(1, tier - 1) for o in e.state.choices[0].rows))
            self.drain(e)
            self.assertNotIn(Action('hero_skill'), e.legal_actions())

    def test_sentry_template_only_four_star_full_reserve_and_three_uses(self):
        e = self.env('机械哨兵')
        c = self.card(e)
        c.tier, c.gold, c.upgrades = 5, True, [12]
        e.change_minerals(20)
        self.assertNotIn(Action('hero_skill'), e.legal_actions())
        c.tier = 4
        for i in range(9, 15): e._set_good(i, 2)
        self.assertNotIn(Action('hero_skill'), e.legal_actions())
        for remaining in (2, 1, 0):
            e._clear_good(9, return_to_pool=True)
            e.change_minerals(3)
            e.step(Action('hero_skill'))
            saved = e.get_state()
            e.set_state(saved)
            e.step(Action('position', 1))
            self.assertEqual(e.state.shop[9], 2)
            self.assertEqual(e.state.hero_state['sentry_remaining'], remaining)
            self.assertNotIn(Action('hero_skill'), e.legal_actions())
            e.step(Action('end_turn'))
        self.assertNotIn(Action('hero_skill'), e.legal_actions())

    def test_queen_grant_no_pool_consumption_and_hatching_across_races(self):
        e = self.env('虫后')
        c = self.card(e, 2, units=())
        self.card(e, 1)
        self.card(e, 3)
        before = sum(e.pool.remaining)
        e.step(Action('hero_skill'))
        saved = e.get_state()
        e.step(Action('position', 2))
        expected = [u.type for u in e.state.board[2].units]
        e.set_state(saved)
        e.step(Action('position', 2))
        self.assertEqual(expected, [u.type for u in e.state.board[2].units])
        self.assertEqual(sum(e.pool.remaining), before)
        self.assertNotIn(Action('hero_skill'), e.legal_actions())
        for slot in (1, 3): e.state.board[slot].race = 0
        counts = [len(e.state.board[i].units) for i in (1, 3)]
        hatch(e, 2, (('Roach', 1),))
        hatch_bulk(e, 2, 'Roach', 2)
        self.assertEqual([len(e.state.board[i].units) for i in (1, 3)], [v + 3 for v in counts])

    def test_tank_upgrade_replacement_and_range_scope(self):
        e = self.env('攻城坦克')
        c = self.card(e, units=('Marine',))
        for upgrades, expected in (([12], 60), ([13], 60), ([27], 62.5),
                                   ([27, 28], 62.5), ([12, 13, 27], 82.5*1.04), ([12, 12], 70*1.02)):
            c.upgrades = upgrades
            self.assertAlmostEqual(e.card_power(c), expected)
            self.assertEqual(tank_range(c), 0)
        c.upgrades = [22]
        self.assertAlmostEqual(e.card_power(c), 60.)
        c.units = [Unit('Zealot')]
        self.assertEqual(e.card_power(c), .7*e.rules.unit_value('Zealot'))  # unsupported ground-only discount
        c.units = [Unit('Marine')]
        c.upgrades = [10, 11, 12, 13, 22, 27]
        self.assertEqual(tank_range(c), 1.5)
        c.units.append(Unit('Marine', True))
        self.assertAlmostEqual(e.card_power(c), 50 * (1 + .1 + .15 + .2 + .2 + .2 + .25 + .15)*1.32)
        self.assertEqual(metadata()['Ultralisk2']['battle'], 'Ultralisk')
        self.assertFalse(metadata()['Ultralisk2']['ranged'])

    def test_range_weights_real_eligible_power_not_unit_count_and_no_runtime_io(self):
        e = self.env('攻城坦克')
        c = self.card(e, units=('Marine', 'Zealot', 'SiegeTank'))
        c.units.append(Unit('Marine', True))
        c.upgrades = [10, 11, 22]
        data = metadata()  # One-time load, before the timed scoring path.
        self.assertTrue(data['Marine']['ranged'] and data['Marine']['biological'])
        self.assertTrue(data['SiegeTank']['ranged'] and not data['SiegeTank']['biological'])
        values=e.rules.reward_unit_values
        raw=e.rules.economic_unit_values
        ground_fraction=(raw['Zealot']+raw['SiegeTank'])/(raw['Marine']+raw['Zealot']+raw['SiegeTank'])
        # The hero adds only its passive range; Spine is scored once by the shared table.
        expected = .15 * (values['Marine'] + values['SiegeTank']*(1-.3*ground_fraction))
        with patch.object(Path, 'read_bytes', side_effect=AssertionError('scoring must not read files')):
            for _ in range(10): self.assertAlmostEqual(tank_unit_bonus(e, c), expected)
        c.units = [Unit('Zealot') for _ in range(200)]
        self.assertEqual(tank_unit_bonus(e, c), 0.)


if __name__ == '__main__':
    unittest.main()
