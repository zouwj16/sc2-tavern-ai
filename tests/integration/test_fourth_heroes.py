"""Fourth-cohort boundaries and prices shared by payment and observations."""
import unittest
from unittest.mock import patch
import numpy as np

from sc2shop.rl.native_environment import NativeTrainingEnv
from sc2shop.native.state import Action, Unit, InvalidAction
from sc2shop.native import heroes_fourth as fourth
from sc2shop.native.events import Event, EventKind
from sc2shop.native.mechanics import TARGETED


class FourthHeroTests(unittest.TestCase):
    def env(self, name):
        e = NativeTrainingEnv(hero=name, observation_encoding='structured-v2')
        e.reset(17)
        return e

    def card(self, e, slot=1, template=2, units=('Marine',)):
        e._enter_card(template, slot)
        c = e.state.board[slot]
        c.units = [Unit(u) for u in units]
        return c

    def test_price_observation_matches_reserve_payment(self):
        for name, ready, template, expected in (
                ('收割者', 0, next(iter(TARGETED)), 2),
                ('收割者', 0, 2, 3), ('使徒', 1, 2, 1),
                ('使徒', 0, 2, 3), ('飞蛇', 0, 2, 2),
                ('解放者', 0, 2, 4), ('解放者', 1, 2, 2)):
            with self.subTest(hero=name, ready=ready, template=template):
                e = self.env(name)
                if name == '使徒': e.state.hero_state['adept_ready'] = ready
                if name == '解放者': e.state.hero_state['liberator_defender'] = ready
                e._set_good(1, template)
                e.state.player['gv_玩家的晶体矿数'] = 10
                obs = e.observe()
                cols=[e.schema['card_features'].index(k) for k in ('shop_purchase_price','shop_triple_price')]
                np.testing.assert_allclose(np.expm1(obs['cards'][0, cols]), [expected]*2, rtol=1e-6)
                e.step(Action('reserve', 1))
                self.assertEqual(e.state.player['gv_玩家的晶体矿数'], 10-expected)

    def test_viper_history_and_discount_survive_json_snapshot(self):
        from sc2shop.rl.native_snapshot import encode, decode
        import json
        e = self.env('飞蛇')
        fourth.purchased(e, 2)
        fourth.prepare(e)
        self.assertEqual(e.purchase_price(2), 3)
        self.assertEqual(e.purchase_price(6), 2)
        saved = json.loads(json.dumps(encode(e.get_state())))
        e.state.hero_purchased.clear()
        e.set_state(decode(saved))
        self.assertEqual(e.state.hero_purchased, {2})
        self.assertEqual(e.purchase_price(2), 3)

    def test_separate_normal_triple_prices_and_zero_floor(self):
        e = self.env('使徒')
        e.state.hero_state['adept_ready'] = 1
        e.state.player['gv_玩家目前卡牌价格不包括三连每次购买完之后就恢复为3'] = 1
        e.state.player['gv_玩家目前三连价格每次购买完之后就恢复为3'] = 5
        e._set_good(1, 2)
        cols=[e.schema['card_features'].index(k) for k in ('shop_purchase_price','shop_triple_price')]
        np.testing.assert_allclose(np.expm1(e.observe()['cards'][0, cols]), [0,3], rtol=1e-6)
        self.card(e, 1); self.card(e, 2)
        e.state.player['gv_玩家的晶体矿数'] = 10
        e.step(Action('buy', 1))
        self.assertEqual(e.state.player['gv_玩家的晶体矿数'], 7)

    def test_factory_manufacturing_is_descending_single_pass(self):
        e = self.env('斯旺')
        fourth.factory_part(e)
        c = e.state.board[1]
        c.units = [Unit('Part') for _ in range(100)]
        fourth.custom_event(e, 1, Event(EventKind.ROUND_END))
        kinds = [u.type for u in c.units]
        self.assertEqual(kinds.count('SJHyperion'), 1)
        self.assertEqual(kinds.count('ThorAP2'), 3)
        self.assertEqual(kinds.count('WarHound'), 4)
        self.assertNotIn('Part', kinds)

    def test_viper_geometric_tier_and_single_charge(self):
        for failures in range(6):
            e = self.env('飞蛇')
            e.state.player['gv_玩家的酒馆等级'] = 6
            with patch.object(e.rng, 'random', side_effect=[.75]*failures+[.25]), patch.object(e.pool, 'draw', return_value=0) as draw:
                e.step(Action('hero_skill'))
            self.assertEqual(draw.call_args.args[1], -max(1, 6-failures))
            self.assertNotIn(Action('hero_skill'), e.legal_actions())

    def test_stetmann_no_round_gas_upgrade_and_entry_discovery(self):
        e = self.env('斯台特曼')
        self.assertEqual(e.state.player['gv_玩家每回合瓦斯补充数'], 0)
        e.state.player['gv_玩家的瓦斯数'] = 0
        e.state.player['gv_玩家的酒馆等级'] = 4
        fourth.upgraded(e)
        self.assertEqual(e.state.player['gv_玩家的瓦斯数'], 2)
        self.card(e)
        rows = e.state.choices[0].rows
        self.assertEqual(len(rows), 3)
        self.assertEqual(len({o.value for o in rows}), 3)
        self.assertTrue(all(o.kind == 4 for o in rows))

    def test_infestor_preserves_upgrades_removes_reactors_and_injects(self):
        e = self.env('感染虫')
        c = self.card(e, units=('Marine', 'Reactor', 'Reactor'))
        c.upgrades = [12]
        c.units[-1].phantom = True
        e.step(Action('hero_skill')); e.step(Action('position', 1))
        self.assertEqual((c.template_id, c.identity, c.race, c.gold), (-3, 8, 1, True))
        self.assertEqual(c.upgrades, [12])
        self.assertEqual([u.type for u in c.units], ['Marine'])
        fourth.custom_event(e, 1, Event(EventKind.ROUND_END))
        self.assertTrue(any(x and x.behavior == 'egg' for x in e.state.board))

    def test_swann_factory_real_mechanical_only_and_not_sellable(self):
        e = self.env('斯旺')
        c = self.card(e, units=('SiegeTank', 'Marine', 'SiegeTank'))
        c.units[-1].phantom = True
        e.step(Action('hero_skill')); e.step(Action('position', 1))
        factory = e.state.board[2]
        self.assertEqual(factory.behavior, 'factory')
        self.assertEqual([u.type for u in factory.units], ['TechLab', 'Part'])
        self.assertEqual(len(c.units), 2)
        minerals = e.state.player['gv_玩家的晶体矿数']
        self.assertNotIn(Action('sell', 2),e.legal_actions())
        self.assertIn(Action('sell', 1),e.legal_actions())
        with self.assertRaises(InvalidAction):e.step(Action('sell', 2))
        self.assertIs(e.state.board[2],factory)
        self.assertEqual(e.state.player['gv_玩家的晶体矿数'], minerals)

    def test_factory_sale_mask_follows_card_after_moving_and_allows_upgrade(self):
        e=self.env('斯旺')
        fourth.factory_part(e)
        factory=e.state.board[1]
        e.state.board[1]=None;e.state.board[7]=factory;factory.location=7
        e.state.player['gv_玩家的瓦斯数']=10
        self.assertNotIn(Action('sell',7),e.legal_actions())
        self.assertIn(Action('upgrade_card',7),e.legal_actions())
        factory.units=[]
        self.assertNotIn(Action('sell',7),e.legal_actions())

    def test_starport_ground_quota_and_end_copy(self):
        e = self.env('星港')
        c = self.card(e, units=('Marine', 'Marine', 'Marine'))
        e.state.player['gv_玩家的酒馆等级'] = 3
        fourth.starport_start(e)
        self.assertEqual([u.type for u in c.units].count('Wraith'), 2)
        c.units.append(Unit('Battlecruiser'))
        fourth.starport_end(e)
        self.assertEqual([u.type for u in c.units].count('Battlecruiser'), 2)

    def test_kerrigan_five_buys_in_one_round_and_initial_template(self):
        e = self.env('凯瑞甘')
        c = self.card(e, units=())
        for _ in range(4): fourth.purchased(e, 2)
        fourth.prepare(e)
        self.assertEqual(e.state.hero_state['kerrigan_buys'], 0)
        for _ in range(5): fourth.purchased(e, 2)
        self.assertEqual(e.state.hero_state['kerrigan_zerg'], 1)
        self.assertEqual(len(c.units), e.rules.templates[2].data['lv_units'])
        count = len(c.units)
        fourth.purchased(e, 2)
        self.assertEqual(len(c.units), count)

    def test_liberator_price_refresh_and_round_reset(self):
        e = self.env('解放者')
        self.assertEqual(e.purchase_price(2), 4)
        e.step(Action('hero_skill'))
        self.assertEqual(e.purchase_price(2), 2)
        self.assertNotIn(Action('refresh'), e.legal_actions())
        self.assertTrue(e.state.player['gv_阻止补充卡牌'])
        e.step(Action('end_turn'))
        e.step(Action('hero_skill'))
        self.assertEqual(e.purchase_price(2), 4)
        self.assertFalse(e.state.player['gv_阻止补充卡牌'])

    def test_disruptor_reserve_tier_and_sticky_six(self):
        e = self.env('干扰者')
        e._set_good(10, 151)  # Named starting template passes the map helper.
        self.assertIn(10, fourth.disruptor_reserves(e))
        e._set_good(9, 2)
        tier = e.rules.templates[2].tier
        e.step(Action('hero_skill'))
        self.assertEqual(e.rules.templates[e.state.shop[9]].tier, tier)
        self.assertEqual(e.state.hero_state['disruptor_charges'], 1)
        e.state.player['gv_玩家的酒馆等级'] = 6
        fourth.upgraded(e)
        fourth.prepare(e)
        self.assertEqual(e.state.hero_state['disruptor_charges'], 1)
        fourth.round_end(e)
        self.assertTrue(e.state.temporary_units)

    def test_jukebox_only_current_tier_is_legal(self):
        for tier in range(1, 7):
            with self.subTest(tier=tier):
                e = self.env('休伯利安点唱机')
                e.state.player['gv_玩家的酒馆等级'] = tier
                if tier==1:
                    self.assertNotIn(Action('hero_skill'),e.legal_actions())
                    with self.assertRaises(InvalidAction):e.step(Action('hero_skill'))
                    self.assertEqual(e.state.hero_state['used'],0)
                    self.assertFalse(e.state.choices)
                    continue
                e.step(Action('hero_skill'))
                self.assertEqual(e.legal_actions(), [Action('choose', tier)])
                self.assertEqual([o.value for o in e.state.choices[0].rows if o.accepts_mouse], [tier])
                e.step(Action('choose', tier))
                for race in e.state.choices[0].rows:
                    if race.accepts_mouse:
                        cards = fourth.jukebox_cards(e, tier, race.value)
                        self.assertTrue(cards)
                        self.assertTrue(all(e.rules.templates[i].tier == tier for i in cards))
                e.step(next(a for a in e.legal_actions() if a.kind == 'choose'))
                template = e.state.choices[0].rows[0].value
                self.assertEqual(e.rules.templates[template].tier, tier)
                e.step(Action('choose', 1))
                self.assertEqual(e.state.hero_state['jukebox_pick1'], template)

    def test_jukebox_three_menus_and_no_pool_consumption(self):
        e = self.env('休伯利安点唱机')
        e.state.player['gv_玩家的酒馆等级']=2
        e.step(Action('hero_skill')); e.step(Action('choose', 2))
        self.assertEqual(e.state.choices[0].purpose, 'hero_jukebox_race')
        e.step(next(a for a in e.legal_actions() if a.kind == 'choose'))
        self.assertEqual(e.state.choices[0].purpose, 'hero_jukebox_card')
        template = e.state.choices[0].rows[0].value
        before = e.pool.remaining[template]
        e.step(Action('choose', 1))
        self.assertEqual(e.pool.remaining[template], before)
        self.assertNotIn(Action('hero_skill'), e.legal_actions())

    def test_jukebox_random_restore_once_and_snapshot_continuation(self):
        import json
        from sc2shop.rl.native_snapshot import encode, decode
        seen = set()
        for seed in range(30):
            e = self.env('休伯利安点唱机')
            e.reset(seed)
            e.state.player['gv_玩家的酒馆等级']=2
            h = e.state.hero_state
            target = h['jukebox_restore_round']
            seen.add(target)
            e.step(Action('hero_skill'))
            e.step(Action('choose', 2))
            e.step(next(a for a in e.legal_actions() if a.kind == 'choose'))
            template = e.state.choices[0].rows[0].value
            e.step(Action('choose', 1))
            self.assertEqual(h['jukebox_pick1'], template)
            while e.state.round < target:
                self.assertNotIn(Action('hero_skill'), e.legal_actions())
                e.step(Action('end_turn'))
            self.assertIn(Action('hero_skill'), e.legal_actions())
            self.assertEqual(h['jukebox_restored'], 1)
            saved = decode(json.loads(json.dumps(encode(e.get_state()))))
            clone = self.env('休伯利安点唱机')
            clone.set_state(saved)
            self.assertEqual(clone.get_state(), e.get_state())
            for env in (e, clone):
                env.step(Action('hero_skill'))
                env.step(Action('choose', 2))
                env.step(next(a for a in env.legal_actions() if a.kind == 'choose'))
                env.step(Action('choose', 1))
                self.assertEqual(env.state.hero_state['jukebox_picks'], 2)
                # Repeated prepare must not grant another charge.
                fourth.prepare(env)
                self.assertNotIn(Action('hero_skill'), env.legal_actions())
                while env.state.round < 15:
                    env.step(Action('end_turn'))
                    self.assertNotIn(Action('hero_skill'), env.legal_actions())
            self.assertEqual(clone.get_state(), e.get_state())
        self.assertEqual(seen, {13, 14, 15})

    def test_jukebox_legacy_state_lazy_schedule_does_not_consume_game_rng(self):
        e = self.env('休伯利安点唱机')
        original_schema = e.schema
        for key in fourth.JUKEBOX_STATE:
            e.state.hero_state.pop(key, None)
        e.set_state(e.get_state())  # Legacy snapshot remains accepted.
        rng = e.rng.getstate()
        e.state.hero_state['used'] = 1
        fourth.prepare(e)
        self.assertEqual(e.rng.getstate(), rng)
        self.assertEqual(e.schema, original_schema)
        self.assertEqual(e.state.hero_state['used'], 1)
        target = e.state.hero_state['jukebox_restore_round']
        e.state.round = target
        fourth.prepare(e)
        self.assertEqual(e.state.hero_state['used'], 0)
        self.assertEqual(e.rng.getstate(), rng)

    def test_jukebox_unspent_charge_does_not_stack(self):
        e = self.env('休伯利安点唱机')
        e.state.player['gv_玩家的酒馆等级']=2
        e.state.round = e.state.hero_state['jukebox_restore_round']
        fourth.prepare(e)
        e.step(Action('hero_skill'))
        e.step(Action('choose', 2))
        e.step(next(a for a in e.legal_actions() if a.kind == 'choose'))
        e.step(Action('choose', 1))
        fourth.prepare(e)
        self.assertNotIn(Action('hero_skill'), e.legal_actions())

    def test_battlecruiser_entry_rearms(self):
        e = self.env('战列巡航舰')
        e.state.player['gv_玩家的酒馆等级'] = 5
        e.step(Action('hero_skill'))
        self.assertEqual(e.state.player['gv_玩家的酒馆等级'], 1)
        self.assertEqual(e.state.player['gv_玩家的升级费用'], 6)
        self.assertNotIn(Action('hero_skill'), e.legal_actions())
        self.card(e)
        self.assertIn(Action('hero_skill'), e.legal_actions())

    def test_overseer_fourth_turn_unlocks_three_and_two_cards(self):
        e = self.env('眼虫')
        self.assertTrue(e.state.player['gv_阻止购买卡牌'])
        for _ in range(3): e.step(Action('end_turn'))
        self.assertEqual(e.state.player['gv_玩家的酒馆等级'], 3)
        self.assertEqual(e.state.player['gv_玩家的升级费用'], 8)
        e.step(Action('choose', 1))
        self.assertEqual(sum(bool(x) for x in e.state.shop[9:]), 2)
        self.assertFalse(e.state.player['gv_阻止购买卡牌'])

    def test_hanson_research_reward_and_zerg_transformation(self):
        e = self.env('汉森博士')
        e.state.player['gv_玩家的酒馆等级'] = 2
        fourth.upgraded(e)
        e.step(Action('choose', 1))
        self.assertEqual(e.state.hero_state['hanson_reward'], 1)
        fourth.round_start(e)
        self.assertIn(16, e.state.shop[9:])
        c = self.card(e); c.race = 1
        e.state.player['gv_玩家的酒馆等级'] = 4
        fourth.upgraded(e)
        e.step(Action('choose', 2))  # Remaining second entry is research 3.
        self.assertEqual(e.state.hero_state['hanson_zerg'], 1)
        self.assertIn(10, c.upgrades)
        self.assertEqual([o.value for o in fourth.upgrade_options(e, 1)], [20,21,23,22,24])


if __name__ == '__main__': unittest.main()
