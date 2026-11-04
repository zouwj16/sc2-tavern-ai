"""Player action gates from the original UI, not just internal rule functions."""
import unittest
from unittest.mock import patch

from sc2shop import Action, InvalidAction, ShopEnv


class ActionRuleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = ShopEnv(max_rounds=15)
        cls.env.reset(seed=7)
        cls.initial = cls.env.get_state()

    def setUp(self):
        self.env.set_state(self.initial)

    def test_support_card_can_be_kept_and_sold_but_never_deployed(self):
        e, r = self.env, self.env.runtime
        templates = r.get('gv_所有卡牌模板')
        # This map retains the support-card UI branch but its initialized
        # packs contain no support templates. Isolate that dormant boundary.
        support = 1
        templates[support]['lv_Identify'] = r.get('ge_卡牌识别符_支援牌')
        e._p('gv_card_templates_of_players_in_shop')[1] = support
        e._setp('gv_玩家的晶体矿数', 20)
        self.assertNotIn(Action('buy', 1), e.legal_actions())
        with self.assertRaises(InvalidAction):
            e.step(Action('buy', 1))
        e.step(Action('reserve', 1))
        self.assertEqual(e._p('gv_card_templates_of_players_in_shop')[9], support)
        self.assertNotIn(Action('play', 1), e.legal_actions())
        self.assertIn(Action('sell_reserve', 1), e.legal_actions())
        with self.assertRaises(InvalidAction):
            e.step(Action('play', 1))
        e.step(Action('sell_reserve', 1))
        self.assertEqual(e._p('gv_card_templates_of_players_in_shop')[9], 0)
        self.assertFalse(any(e.observe()['board']))

    def test_source_sale_lock_is_respected_and_unlock_restores_sale(self):
        e, r = self.env, self.env.runtime
        e.step(Action('buy', 1))
        r.call('gf_锁定解锁指定卡牌', 1, 1)
        before = e.observe()
        self.assertNotIn(Action('sell', 1), e.legal_actions())
        with self.assertRaises(InvalidAction):
            e.step(Action('sell', 1))
        self.assertEqual(before, e.observe())
        r.call('gf_锁定解锁指定卡牌', 1, 1)
        self.assertIn(Action('sell', 1), e.legal_actions())
        e.step(Action('sell', 1))
        self.assertFalse(any(e.observe()['board']))

    def test_foreground_position_selector_suspends_effect_target(self):
        e, r = self.env, self.env.runtime
        r.call('gf_EnterACardToABlankPosition', 1, 1, 1, True)
        r.call('gf_EnterACardToABlankPosition', 1, 109, 2, True)
        self.assertTrue(e._p('gv_应用效果中'))
        before = e.observe()['board'][0]
        # Exercise the original modal stack: StartSelectPosition hides an
        # existing effect dialog, and ActSelectPosition restores it afterwards.
        e._setp('gv_选择场上位置效果触发器', None)
        r.call('gf_StartSelectPosition', 1, 0, False, '', '7', 0)
        self.assertEqual(e.legal_actions(), [Action('position', 7)])
        with self.assertRaises(InvalidAction):
            e.step(Action('choice_button'))
        e.step(Action('position', 7))
        self.assertEqual(e._p('gv_chosen_position'), 7)
        self.assertFalse(e._p('gv_选择场上位置中'))
        self.assertTrue(e._p('gv_应用效果中'))
        self.assertEqual(set(e.legal_actions()), {Action('position', 1), Action('choice_button')})
        after = e.step(Action('position', 1))[0]
        self.assertNotEqual(before['race'], after['board'][0]['race'])

    def test_shop_interaction_gate_blocks_all_commands(self):
        self.env.runtime.set('gv_canShopInteract', False)
        self.assertFalse(self.env.legal_actions())
        self.assertFalse(any(self.env.action_mask()))
        with self.assertRaises(InvalidAction):
            self.env.step(Action('freeze'))

    def test_selection_context_matches_original_card_selectors(self):
        e, r = self.env, self.env.runtime
        r.call('gf_EnterACardToABlankPosition', 1, 1, 1, True)
        e._setp('gv_玩家已选择的卡牌', 1)
        selected = []
        original = r.call
        def spy(name, *args):
            if name == 'gf_角色购买某张卡牌前':
                selected.append((e._p('gv_玩家已选择的卡牌'),
                                 e._p('gv_玩家已选择的陈列商品')))
            return original(name, *args)
        with patch.object(r, 'call', side_effect=spy):
            e.legal_actions()
        self.assertTrue(selected)
        self.assertTrue(all(board == 0 and shop > 0 for board, shop in selected))
        self.assertEqual(e._p('gv_玩家已选择的卡牌'), 1)
        # Before a board sale, the old shop selection must also be cleared.
        e._setp('gv_玩家已选择的陈列商品', 2)
        sale_context = []
        def sell_spy(name, *args):
            if name == 'gf_尝试出售场上卡牌':
                sale_context.append((e._p('gv_玩家已选择的卡牌'),
                                     e._p('gv_玩家已选择的陈列商品')))
            return original(name, *args)
        with patch.object(r, 'call', side_effect=sell_spy):
            e.step(Action('sell', 1))
        self.assertEqual(sale_context, [(1, 0)])


class HeroActionRuleTests(unittest.TestCase):
    def test_live_refresh_cost_and_temporary_skill_gate(self):
        e = ShopEnv(heroes=('跳虫',))
        e.reset(seed=7)
        for _ in range(10):
            choices = [a for a in e.legal_actions() if a.kind == 'choose']
            if not choices:break
            e.step(choices[0])
        r = e.runtime
        hero_vars = e._p('gv_Player_Hero_Var_Int')[1]
        contributions = r.get('ge_HeroVar_Artanis_Int6_Artanis_CardCount')
        # The source's pre-upgrade event vetoes spending minerals when the
        # Zergling resource is insufficient. A mask query must not keep that
        # temporary veto or consume the resource when the cost is affordable.
        cost = e._p('gv_玩家的升级费用')
        e._setp('gv_玩家的晶体矿数', 20)
        hero_vars[contributions] = 0
        self.assertNotIn(Action('upgrade_tavern'), e.legal_actions())
        self.assertTrue(e._p('gv_本次升级酒馆等级可进行'))
        hero_vars[contributions] = cost
        self.assertIn(Action('upgrade_tavern'), e.legal_actions())
        self.assertEqual(hero_vars[contributions], cost)
        hero_vars[contributions] = 0
        e._setp('gv_玩家免费刷新次数', 0)
        e._setp('gv_玩家的晶体矿数', 1)
        e._setp('gv_玩家主动刷新陈列商品需要晶体矿数', 1)
        rng = r.host.rng.getstate()
        # The original Zergling price callback doubles 1 to 2, so the stale
        # stored price must not authorize a refresh with only 1 mineral.
        self.assertNotIn(Action('refresh'), e.legal_actions())
        self.assertEqual(e._p('gv_玩家主动刷新陈列商品需要晶体矿数'), 1)
        with self.assertRaises(InvalidAction):e.step(Action('refresh'))
        # Conversely, a new contribution permits a 1-mineral refresh even if
        # the previous refresh stored a price of 2.
        hero_vars[contributions] = 1
        e._setp('gv_玩家主动刷新陈列商品需要晶体矿数', 2)
        for _ in range(3):self.assertIn(Action('refresh'), e.legal_actions())
        self.assertEqual(hero_vars[contributions], 1)
        self.assertEqual(e._p('gv_玩家主动刷新陈列商品需要晶体矿数'), 2)
        self.assertEqual(r.host.rng.getstate(), rng)
        e.step(Action('refresh'))
        self.assertEqual(e._p('gv_玩家的晶体矿数'), 0)
        self.assertEqual(hero_vars[contributions], 0)
        self.assertTrue(any(a.kind == 'hero_skill' for a in e.legal_actions()))
        r.set('gv_暂时禁用角色技能按钮', True)
        self.assertFalse(any(a.kind == 'hero_skill' for a in e.legal_actions()))
        with self.assertRaises(InvalidAction):e.step(Action('hero_skill', 1, 0))


if __name__ == '__main__':unittest.main()
