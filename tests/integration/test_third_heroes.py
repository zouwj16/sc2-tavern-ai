"""Map-derived boundaries for the third hero cohort and policy observations."""
import unittest
from unittest.mock import patch
import numpy as np

from sc2shop.rl.native_environment import NativeTrainingEnv
from sc2shop.native.state import Action, Unit, ChoiceOption, InvalidAction
from sc2shop.native import heroes, heroes_third as third


class ThirdHeroTests(unittest.TestCase):
    def env(self, name):
        e = NativeTrainingEnv(hero=name, observation_encoding='structured-v2')
        e.reset(17)
        return e

    def card(self, e, slot=1, template=2, units=('Marine',)):
        e._enter_card(template, slot)
        c = e.state.board[slot]
        c.units = [Unit(u) for u in units]
        return c

    def use(self, e, slot=None):
        e.step(Action('hero_skill'))
        if slot is not None:
            e.step(Action('position', slot))

    def test_colossus_batch_fuses_before_queued_branch_choice(self):
        for template,partner,picks in ((86,13,(1,)),(140,23,(1,)),(143,13,(2,)),(146,13,(1,1))):
            with self.subTest(template=template):
                e=self.env('巨像')
                # Conditional shop fixture: full reserve and an already earned
                # free skill. The whole subsequent chain uses legal actions.
                for i in range(1,9):e._clear_good(i,return_to_pool=True)
                for i in range(9,15):e._set_good(i,21)
                for i,t in enumerate((partner,template,89),1):e._set_good(i,t)
                e.state.hero_state['colossus_cost']=0
                for action in (Action('hero_skill'),Action('position',2),Action('position',1)):
                    self.assertIn(action,e.legal_actions());e.step(action)
                card=e.state.board[2]
                self.assertEqual([r.template for r in card.rules],[template,partner])
                from collections import Counter
                before=Counter(u.type for u in card.units)
                for pick in picks:
                    action=Action('choose',pick)
                    self.assertIn(action,e.legal_actions());e.step(action)
                self.assertEqual({r.template for r in card.rules},{template})
                if template==86:self.assertEqual(card.rules[0].variant,(3,))
                # Removing obsolete skills does not erase the partner's units.
                for kind in e.rules.templates[partner].data['lv_unitType']['values'].values():
                    self.assertGreaterEqual(sum(u.type==kind for u in card.units),before[kind])
                e.set_state(e.get_state())

    def test_drill_invest_income_cap_and_level_reset(self):
        e = self.env('德拉肯钻机')
        e.state.player['gv_玩家的晶体矿数'] = 8
        self.use(e)
        self.assertEqual(e.state.hero_state['drill_points'], 5)
        self.assertEqual(e.state.player['gv_玩家的晶体矿数'], 3)
        e.step(Action('end_turn'))
        self.assertEqual(e.state.player['gv_玩家的晶体矿数'], 5)
        self.assertNotIn(Action('hero_skill'), e.legal_actions())
        heroes.upgraded(e)
        e.state.hero_state['drill_points'] = 9
        self.use(e)
        self.assertEqual(e.state.hero_state['drill_points'], 12)
        self.assertEqual(e.state.player['gv_玩家的晶体矿数'], 0)

    def test_drill_cap_keeps_full_cost_and_caps_deployment_observation(self):
        from sc2shop.native.structured_observation_v2 import HERO_FEATURES
        e = self.env('德拉肯钻机')
        e.state.hero_state['drill_points'] = 12
        e.state.player['gv_玩家的晶体矿数'] = 7
        self.use(e)
        self.assertEqual(e.state.hero_state['drill_points'], 12)
        self.assertEqual(e.state.player['gv_玩家的晶体矿数'], 2)
        e.state.player['gv_玩家的晶体矿数'] = 0
        third.round_start_income(e)
        self.assertEqual(e.state.player['gv_玩家的晶体矿数'], 4)
        index = HERO_FEATURES.index('drill_points')
        for points in (0, 9, 12, 14, 999):
            e.state.hero_state['drill_points'] = points
            observed = e.observe()['hero_features'][0, index]
            self.assertAlmostEqual(float(observed), float(np.log1p(min(points, 12))), places=6)
            self.assertEqual(e.state.hero_state['drill_points'], points)

    def test_scv_no_initial_charge_two_per_turn_real_addons(self):
        e = self.env('SCV')
        c = self.card(e, units=('Reactor',))
        self.assertNotIn(Action('hero_skill'), e.legal_actions())
        e.step(Action('end_turn'))
        self.assertEqual(e.state.hero_state['scv_charges'], 1)
        e.state.hero_state['scv_charges'] = 5
        self.use(e, 1)
        self.assertEqual(c.units[0].type, 'TechLab')
        self.use(e, 1)
        self.assertEqual(c.units[0].type, 'Reactor')
        self.assertEqual(e.state.hero_state['scv_charges'], 3)
        self.assertNotIn(Action('hero_skill'), e.legal_actions())
        e.step(Action('end_turn'))
        c.units = [Unit('TechLab', True)]
        self.assertFalse(third.targets(e))
        c.units.append(Unit('TechReactor'))
        self.assertFalse(third.targets(e))

    def test_immortal_returns_template_only_and_gold_pool(self):
        e = self.env('不朽者')
        c = self.card(e)
        c.gold = True
        c.upgrades = [12]
        with patch.object(e.pool, 'return_card', wraps=e.pool.return_card) as returned:
            self.use(e, 1)
        self.assertEqual(returned.call_count, 2)
        self.assertIsNone(e.state.board[1])
        self.assertEqual(e.state.shop[9], 2)
        e.step(Action('play', 1))
        c = next(c for c in e.state.board if c)
        self.assertFalse(c.gold)
        self.assertNotIn(12, c.upgrades)

    def test_immortal_full_reserve_does_not_auto_deploy(self):
        e = self.env('不朽者')
        self.card(e)
        for i in range(9, 15): e._set_good(i, 6)
        self.use(e, 1)
        self.assertFalse(any(e.state.board))
        self.assertEqual(e.state.shop[9:15], [6]*6)

    def test_medic_round_robin_keeps_specials_and_promotes_phantoms(self):
        e = self.env('医疗兵')
        c = self.card(e, units=('Marine', 'Marine', 'Marine', 'SiegeTank', 'HiveMindEmulator', 'Reactor', 'VoidPylon'))
        c.units[0].phantom = True
        a = self.card(e, 2, units=())
        b = self.card(e, 4, units=())
        with patch.object(e.rng, 'randint', return_value=0): self.use(e, 1)
        self.assertEqual([u.type for u in c.units], ['Reactor', 'VoidPylon'])
        self.assertEqual([len(a.units), len(b.units)], [2, 1])
        self.assertTrue(all(not u.phantom for x in (a,b) for u in x.units))
        self.assertEqual(e.state.board[1], c)

    def test_abathur_discount_six_star_free_and_three_draws(self):
        e = self.env('阿巴瑟')
        c = self.card(e)
        heroes.upgraded(e)
        self.assertEqual(e.state.hero_state['abathur_cost'], 1)
        c.tier = 6
        e.state.player['gv_玩家的晶体矿数'] = 0
        e.state.player['gv_玩家的升级费用'] = 1
        with patch.object(e.pool, 'take_discover', wraps=e.pool.take_discover) as draw:
            self.use(e, 1)
        self.assertEqual([call.args[0] for call in draw.call_args_list], [1, 2, 3])
        self.assertEqual(e.state.player['gv_玩家的升级费用'], 0)
        self.assertEqual(e.state.hero_state['abathur_cost'], 1)
        self.assertTrue(all(e.rules.templates[o.value].tier == 6 for o in e.state.choices[0].rows))
        e.step(Action('choose', 1)); e.step(Action('end_turn'))
        self.card(e)
        self.use(e, 1)
        self.assertEqual(e.state.hero_state['abathur_cost'], 2)

    def test_colossus_refresh_cost_reset_and_shop_pool_order(self):
        e = self.env('巨像')
        self.assertEqual(e.state.hero_state['colossus_cost'], 15)
        heroes.refreshed(e)
        self.assertEqual(e.state.hero_state['colossus_cost'], 14)
        e.step(Action('end_turn'))
        self.assertEqual(e.state.hero_state['colossus_cost'], 14)
        for i in range(1, 9): e._clear_good(i, return_to_pool=True)
        for i in range(1, 8): e._set_good(i, 2)
        for i in range(1, 8): self.card(e, i, template=6)
        e.state.player['gv_玩家的晶体矿数'] = 14
        with patch.object(e.pool, 'return_card', wraps=e.pool.return_card) as returned:
            self.use(e)
        self.assertEqual(e.state.shop[9:15], [2]*6)
        self.assertFalse(any(e.state.shop[1:9]))
        # First five have reserve space afterwards; seventh fails to receive.
        self.assertEqual(returned.call_count, 6)
        self.assertEqual(e.state.hero_state['colossus_cost'], 13)

    def test_viking_no_cancel_bounds_and_discovery_before_removal(self):
        e = self.env('维京战机')
        c = self.card(e)
        c.tier = 7
        self.use(e, 1)
        self.assertNotIn(Action('choice_button'), e.legal_actions())
        with self.assertRaises(InvalidAction):
            e.step(Action('choice_button'))
        e.step(Action('choose', 1))
        self.assertEqual(c.tier, 7)
        heroes.round_start(e)
        c.tier = 0
        self.use(e, 1)
        self.assertNotIn(Action('choose', 3), e.legal_actions())
        e.step(Action('choose', 2))
        self.assertEqual(c.tier, 1)
        heroes.round_start(e)
        c.tier = 7
        self.use(e, 1); e.step(Action('choose', 3))
        self.assertIsNone(e.state.board[1])
        self.assertTrue(all(e.rules.templates[o.value].tier == 6 for o in e.state.choices[0].rows))

    def test_viking_target_choices_restore_and_once_per_round(self):
        for option in (1, 2, 3):
            with self.subTest(option=option):
                e = self.env('维京战机')
                self.card(e, slot=1)
                self.card(e, slot=2).tier = 3
                original_tier = e.state.board[1].tier
                money = e.state.player['gv_玩家的晶体矿数']
                e.step(Action('hero_skill'))
                self.assertEqual(set(e.legal_actions()), {Action('position', 1), Action('position', 2)})
                e.restore_replay(e.replay_state())
                e.step(Action('position', 2))
                e.restore_replay(e.replay_state())
                self.assertEqual(set(e.legal_actions()), {Action('choose', i) for i in (1, 2, 3)})
                self.assertEqual(e.state.choices[0].linked, 2)
                self.assertEqual(e.state.hero_state['used'], 0)
                steps = e.steps
                for invalid in (Action('choice_button'), Action('choice_button', 2),
                                Action('hero_skill'), Action('position', 1)):
                    with self.assertRaises(InvalidAction): e.step(invalid)
                    self.assertEqual(e.steps, steps)
                    self.assertEqual(e.state.choices[0].linked, 2)
                e.step(Action('choose', option))
                self.assertEqual(e.state.board[1].tier, original_tier)
                if option == 3:
                    self.assertIsNone(e.state.board[2])
                    self.assertEqual(e.state.choices[0].purpose, 'hero_discover')
                    e.step(Action('choose', 1))
                else:
                    self.assertEqual(e.state.board[2].tier, 4 if option == 1 else 2)
                self.assertEqual(e.state.player['gv_玩家的晶体矿数'], money)
                self.assertEqual(e.state.hero_state['used'], 1)
                self.assertNotIn(Action('hero_skill'), e.legal_actions())
                e.step(Action('end_turn'))
                self.assertIn(Action('hero_skill'), e.legal_actions())

    def test_colossus_keeps_first_pending_deployment(self):
        e = self.env('巨像')
        for i in range(1, 9): e._clear_good(i, return_to_pool=True)
        for i in range(9, 15): e._set_good(i, 6)
        e._set_good(1, 5); e._set_good(2, 9)
        e.state.player['gv_玩家的晶体矿数'] = 15
        self.use(e)
        self.assertEqual(e.state.selection.template, 5)
        saved = e.get_state()
        e.set_state(saved)
        self.assertEqual(e.state.selection.template, 5)

    def test_evolution_refresh_cost_snapshot_and_observation(self):
        e = self.env('进化腔')
        self.assertNotIn(Action('hero_skill'), e.legal_actions())
        e.step(Action('end_turn'))
        self.use(e)
        self.assertEqual(len(e.state.choices[0].rows), 5)
        e.state.hero_state['evolution_free'] = 1
        e.state.player['gv_玩家的晶体矿数'] = 1
        saved = e.get_state()
        first = e.step(Action('choice_button'))
        rows = e.state.choices[0].options
        e.set_state(saved)
        second = e.step(Action('choice_button'))
        self.assertEqual(rows, e.state.choices[0].options)
        for key in ('cards', 'global', 'mask', 'heroes', 'hero_features'):
            np.testing.assert_array_equal(first[0][key], second[0][key])
        for a, b in zip(first[0]['sequences'], second[0]['sequences']):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(e.state.hero_state['evolution_refreshes'], 1)
        self.assertEqual(e.state.player['gv_玩家的晶体矿数'], 1)
        e.step(Action('choice_button'))
        self.assertEqual(e.state.player['gv_玩家的晶体矿数'], 0)
        self.assertNotIn(Action('choice_button'), e.legal_actions())
        c = e.state.choices[0]
        a = ChoiceOption(0, 2, value_string='Zergling|Viper')
        b = ChoiceOption(0, 3, value_string='Zergling|Viper')
        d = ChoiceOption(0, 2, value_string='Viper|Zergling')
        self.assertEqual(len({str(e.encoder.option_sequence(e.state,c,x)) for x in (a,b,d)}), 3)

    def test_evolution_mask_and_free_empty_exit(self):
        e = self.env('进化腔')
        e.step(Action('end_turn')); self.use(e)
        choice = e.state.choices[0]
        choice.options = [ChoiceOption(0, 1, value_string='Roach|Ravager'),
                          ChoiceOption(0, 1, value_string='Zergling|Hydralisk')]
        card = self.card(e, units=('Zergling',))
        self.assertEqual([a.index for a in e.legal_actions() if a.kind == 'choose'], [2])
        card.units = [Unit('Larva', phantom=True)]
        self.assertEqual([a.index for a in e.legal_actions() if a.kind == 'choose'], [1, 2])
        variants = {r['lv_原类型']: r['lv_精英变种'] for r in e.rules.static_arrays['gv_精英单位类型']['values'].values()}
        card.units = [Unit(variants['Zergling'])]
        self.assertEqual([a.index for a in e.legal_actions() if a.kind == 'choose'], [2])
        choice.options[1] = ChoiceOption(0, 1, value_string='Zergling|' + variants['Zergling'])
        self.assertEqual([a.index for a in e.legal_actions() if a.kind == 'choose'], [1])
        for free, minerals in ((0, 0), (0, 1), (1, 0)):
            e.state.hero_state['evolution_free'] = free
            e.state.player['gv_玩家的晶体矿数'] = minerals
            self.assertIn(Action('choose', 1), e.legal_actions())
            self.assertEqual(Action('choice_button') in e.legal_actions(), bool(free or minerals))
        e.step(Action('choose', 1))
        self.assertFalse(e.state.choices)
        self.assertEqual(e.state.hero_state['evolution_free'], 1)
        self.assertEqual(e.state.player['gv_玩家的晶体矿数'], 0)
        self.assertEqual(card.units[0].type, variants['Zergling'])

    def test_evolution_larva_elites_phantoms_and_per_card_quota(self):
        e = self.env('进化腔')
        a = self.card(e, units=('Larva','Zergling','Zergling'))
        b = self.card(e, 2, units=('Zergling','Zergling'))
        b.units[0].phantom = True
        e.step(Action('end_turn')); self.use(e)
        c = e.state.choices[0]
        variants = {r['lv_原类型']:r['lv_精英变种'] for r in e.rules.static_arrays['gv_精英单位类型']['values'].values()}
        b.units[0].type = variants['Zergling']
        third.choose(e, c, ChoiceOption(0, 1, value_string='Zergling|Hydralisk'))
        self.assertEqual([u.type for u in a.units[:3]], ['Hydralisk','Zergling','Zergling'])
        self.assertEqual(b.units[0].type, variants['Hydralisk'])
        self.assertTrue(b.units[0].phantom)


if __name__ == '__main__': unittest.main()
