import unittest

from sc2shop import ShopEnv, Action, InvalidAction
from sc2shop.galaxy import GalaxyError
from sc2shop.transaction import transaction


class ShopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env=ShopEnv(max_rounds=3)
        cls.env.reset(seed=7)
        cls.initial=cls.env.get_state()

    def setUp(self):self.env.set_state(self.initial)

    def test_initial_and_round_income(self):
        obs=self.env.observe()
        self.assertEqual((obs['round'],obs['minerals'],obs['gas'],obs['upgrade_cost']),(1,3,0,5))
        obs,rew,terminated,truncated,_=self.env.step(Action('end_turn'))
        self.assertEqual((obs['round'],obs['minerals'],obs['gas']),(2,4,1))
        self.assertEqual((rew,terminated,truncated),(0,False,False))

    def test_buy_sell(self):
        env=self.env
        obs,*_=env.step(Action('buy',1))
        self.assertEqual(obs['minerals'],0)
        self.assertEqual(sum(c is not None for c in obs['board']),1)
        obs,*_=env.step(Action('sell',1))
        self.assertEqual(obs['minerals'],1)
        self.assertFalse(any(obs['board']))

    def test_no_hero_cannot_swap_occupied_or_empty_positions(self):
        env = self.env
        env.step(Action('buy', 1))
        env.runtime.call('gf_EnterACardToABlankPosition', 1, 23, 2, True)
        before, snapshot = env.observe(), env.get_state()
        self.assertFalse(any(a.kind in ('swap', 'hero_skill', 'position') for a in env.legal_actions()))
        mask = env.action_mask()
        for i, action in enumerate(env.actions):
            if action.kind == 'swap':
                self.assertFalse(mask[i])
        for target in (2, 3):
            with self.assertRaises(InvalidAction):
                env.step(Action('swap', 1, target))
        self.assertEqual(before, env.observe())
        actual = env.step(Action('end_turn'))[0]
        env.set_state(snapshot)
        self.assertEqual(actual, env.step(Action('end_turn'))[0])

    def test_reserve_play(self):
        obs,*_=self.env.step(Action('reserve',1))
        self.assertEqual(obs['minerals'],0)
        self.assertIsNotNone(obs['reserve'][0])
        obs,*_=self.env.step(Action('play',1))
        self.assertIsNone(obs['reserve'][0])
        self.assertIsNotNone(obs['board'][0])

    def test_hercules_skill_enters_source_position_selection_once(self):
        env = ShopEnv(heroes=('大力神',))
        env.reset(seed=7)
        # Resolve the map's opening reward before using shop buttons.
        for _ in range(10):
            choices = [a for a in env.legal_actions() if a.kind == 'choose']
            if not choices:
                break
            env.step(choices[0])
        env.runtime.call('gf_EnterACardToABlankPosition', 1, 1, 1, True)
        env.runtime.call('gf_EnterACardToABlankPosition', 1, 23, 2, True)
        before = env.observe()['board']
        env.step(Action('hero_skill', 1, 1))
        self.assertIn(Action('position', 2), env.legal_actions())
        env.step(Action('position', 2))
        after = env.observe()['board']
        self.assertEqual(after[1]['template_id'], before[0]['template_id'])
        self.assertEqual(after[0]['template_id'], before[1]['template_id'])
        env.step(Action('hero_skill', 1, 1))
        self.assertFalse(any(a.kind in ('position', 'swap') for a in env.legal_actions()))

    def test_freeze(self):
        before=self.env.observe()['shop']
        self.env.step(Action('freeze'))
        obs,*_=self.env.step(Action('end_turn'))
        self.assertEqual(before,obs['shop'])
        self.assertFalse(obs['frozen'])

    def test_snapshot_rng_and_query_purity(self):
        env=self.env
        state=env.get_state()
        expected=env.step(Action('refresh'))[0]
        env.set_state(state)
        for _ in range(4):env.observe();env.action_mask()
        actual=env.step(Action('refresh'))[0]
        self.assertEqual(expected,actual)

    def test_invalid_and_failure_rollback(self):
        env=self.env
        before=env.observe()
        with self.assertRaises(InvalidAction):env.step(Action('upgrade_tavern'))
        self.assertEqual(before,env.observe())
        original=env._apply
        def fail(action):
            original(action)
            raise GalaxyError('Injected failure after actual source mutation')
        env._apply=fail
        try:
            with self.assertRaises(GalaxyError):env.step(Action('refresh'))
        finally:env._apply=original
        self.assertEqual(before,env.observe())
        expected=env.step(Action('refresh'))[0]
        env.set_state(self.initial)
        self.assertEqual(expected,env.step(Action('refresh'))[0])

    def test_horizon(self):
        self.env.step(Action('end_turn'))
        self.env.step(Action('end_turn'))
        obs,_,term,trunc,_=self.env.step(Action('end_turn'))
        self.assertFalse(term)
        self.assertTrue(trunc)
        self.assertEqual(obs['round'],3)
        self.assertFalse(any(obs['action_mask']))
        with self.assertRaises(InvalidAction):self.env.step(Action('end_turn'))

    def test_free_refresh_before_minerals(self):
        env=self.env
        env.runtime.call('gf_ChangeFreeFresh',1,1,False)
        obs,*_=env.step(Action('refresh'))
        self.assertEqual((obs['minerals'],obs['free_refreshes']),(3,0))

    def test_triple_and_reward(self):
        env=self.env;r=env.runtime
        t=env._p('gv_card_templates_of_players_in_shop')[1]
        # Scenario fixture: two earlier purchases of the same source template.
        r.call('gf_EnterACardToABlankPosition',1,t,1,True)
        r.call('gf_EnterACardToABlankPosition',1,t,2,True)
        obs,*_=env.step(Action('buy',1))
        board=[c for c in obs['board'] if c]
        self.assertEqual(len(board),1)
        self.assertTrue(board[0]['golden'])
        self.assertIsNotNone(obs['pending_choice'])
        self.assertNotIn(Action('end_turn'),env.legal_actions())
        for _ in range(8):
            if not obs['pending_choice'] and not obs['position_pending']:break
            obs,*_=env.step(env.legal_actions()[0])
        self.assertIsNone(obs['pending_choice'])
        self.assertEqual(sum(c is not None for c in obs['board']+obs['reserve']),2)

    def test_upgrade_choice(self):
        env=self.env
        env.step(Action('buy',1))
        env._setp('gv_玩家的瓦斯数',6)
        before=env.observe()
        obs,*_=env.step(Action('upgrade_card',1))
        self.assertLess(obs['gas'],before['gas'])
        self.assertIsNotNone(obs['pending_choice'])
        obs,*_=env.step(env.legal_actions()[0])
        self.assertIsNone(obs['pending_choice'])
        self.assertGreater(obs['board'][0]['state']['lv_effects'],before['board'][0]['state']['lv_effects'])

    def test_triple_from_reserve(self):
        env=self.env;r=env.runtime
        t=env._p('gv_card_templates_of_players_in_shop')[1]
        env.step(Action('reserve',1))
        r.call('gf_EnterACardToABlankPosition',1,t,1,True)
        r.call('gf_EnterACardToABlankPosition',1,t,2,True)
        obs,*_=env.step(Action('play',1))
        self.assertIsNone(obs['reserve'][0])
        board=[c for c in obs['board'] if c]
        self.assertEqual(len(board),1)
        self.assertTrue(board[0]['golden'])
        self.assertEqual(obs['minerals'],0)

    def test_frozen_markers_do_not_accumulate_between_rounds(self):
        env=self.env
        env.step(Action('freeze'))
        self.assertTrue(env.runtime.call('gf_玩家锁定依然生效',1))
        env.step(Action('end_turn'))
        markers=[u for u in env.runtime.host.handles['units'] if u['type']=='ResourceBlocker' and u['alive']]
        self.assertEqual(len(markers),0)
        self.assertFalse(env.runtime.call('gf_玩家锁定依然生效',1))

    def test_masks_do_not_spend_one_purchase_discount(self):
        env=self.env
        name='gv_玩家目前卡牌价格不包括三连每次购买完之后就恢复为3'
        env._setp(name,1)
        for _ in range(3):env.action_mask()
        self.assertEqual(env._p(name),1)
        obs,*_=env.step(Action('buy',1))
        self.assertEqual(obs['minerals'],2)

    def test_reward_exception_rolls_back(self):
        env=self.env
        before=env.observe()
        def fail(*args):raise RuntimeError('reward failed')
        env.reward_fn=fail
        try:
            with self.assertRaisesRegex(RuntimeError,'reward failed'):env.step(Action('refresh'))
        finally:env.reward_fn=None
        self.assertEqual(before,env.observe())


if __name__=='__main__':unittest.main()
