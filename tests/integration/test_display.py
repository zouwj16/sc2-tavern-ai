import unittest
from sc2shop import ShopEnv, Action


class DisplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = ShopEnv(max_rounds=20)
        cls.env.reset(seed=7)
        cls.initial = cls.env.get_state()

    def setUp(self):
        self.env.set_state(self.initial)

    def upgrade_choice(self):
        e = self.env
        e.step(Action('buy', 1))
        e._setp('gv_玩家的瓦斯数', 6)
        return e.step(Action('upgrade_card', 1))[0]

    def test_upgrade_names_effects_and_applied_upgrade(self):
        obs = self.upgrade_choice()
        view = obs['choice_view']
        self.assertEqual(len(view['options']), obs['pending_choice']['lv_选项数量'])
        for item in view['options']:
            self.assertTrue(item['title'])
            self.assertTrue(item['description'])
            self.assertEqual(item['title'], item['upgrade']['name'])
        self.assertEqual(view['button']['label'], '放弃')
        self.assertIn('返还1瓦斯', view['button']['description'])
        chosen = view['options'][0]['upgrade']
        obs = self.env.step(Action('choose', 1))[0]
        self.assertIn(chosen, obs['board'][0]['upgrades'])

    def test_triple_reward_card_information_and_receipt(self):
        e, r = self.env, self.env.runtime
        template = e._p('gv_card_templates_of_players_in_shop')[1]
        for slot in (1, 2):
            r.call('gf_EnterACardToABlankPosition', 1, template, slot, True)
        obs = e.step(Action('buy', 1))[0]
        self.assertTrue(obs['board'][0]['golden'])
        view = obs['choice_view']
        self.assertEqual(len(view['options']), obs['pending_choice']['lv_选项数量'])
        for item in view['options']:
            if 'card' in item:
                self.assertEqual(item['title'], item['card']['name'])
                self.assertTrue(item['card']['units'])
                self.assertEqual(item['description'], item['card']['description'])
            else:
                self.assertEqual(item['title'], item['upgrade']['name'])
                self.assertTrue(item['description'])
            self.assertNotRegex(item['description'], r'~\w+~')
        reward = view['options'][0]['value']
        obs = e.step(Action('choose', 1))[0]
        self.assertIn(reward, [c['template_id'] for c in obs['board']+obs['reserve'] if c])

    def test_live_task_progress_and_golden_description(self):
        e, r = self.env, self.env.runtime
        e._p('gv_card_templates_of_players_in_shop')[1] = 1
        card = e.step(Action('buy', 1))[0]['board'][0]
        self.assertEqual(card['tasks'], [{'slot': 7, 'current': 1, 'target': 2, 'completed': False}])
        r.call('gf_EnterACardToABlankPosition', 1, 23, 2, True)
        card = e.observe()['board'][0]
        self.assertEqual(card['tasks'][0]['current'], 2)
        self.assertTrue(card['tasks'][0]['completed'])
        self.assertEqual(e.observe()['minerals'], 1)
        source = e._p('gv_cards_of_players')[1]
        source['lv_evolved'] = True
        card = e.observe()['board'][0]
        self.assertIn(source['lv_description2'], card['description'])
        self.assertIn('2晶体矿', card['description'])

    def test_default_option_body_corner_text_and_disabled_display(self):
        self.upgrade_choice()
        e, r = self.env, self.env.runtime
        _, dialog = e._choice()
        options = e._field(dialog, 'lv_所有选项')
        for key, value in [('lv_类型', 0), ('lv_标题', '角色选项'), ('lv_文本', '完整效果\n第二行'),
                           ('lv_文本左上角', '代价 2'), ('lv_文本右上角', '限一次')]:
            options[1][r.name(key)] = value
        options[2][r.name('lv_接受鼠标')] = False
        options[2][r.name('lv_类型')] = 3
        view = e.observe()['choice_view']
        self.assertEqual(view['options'][0]['description'], '完整效果\n第二行')
        self.assertEqual(view['options'][0]['top_left'], '代价 2')
        self.assertFalse(view['options'][1]['enabled'])
        self.assertEqual(len(view['options']), 4)
        self.assertNotIn(Action('choose', 2), e.legal_actions())

    def test_second_footer_button_keeps_refund_semantics(self):
        before = self.upgrade_choice()
        e, r = self.env, self.env.runtime
        _, dialog = e._choice()
        for name in ('lv_下方触发器', 'lv_下方按钮文本', 'lv_下方按钮提示说明', 'lv_点击下方按钮关闭对话框'):
            dialog[r.name(name+'2')] = e._field(dialog, name)
        dialog[r.name('lv_下方触发器')] = None
        self.assertIn(Action('choice_button', 2), e.legal_actions())
        self.assertEqual(e.observe()['choice_view']['button2']['label'], '放弃')
        after = e.step(Action('choice_button', 2))[0]
        self.assertEqual(after['gas'], before['gas']+1)
        self.assertIsNone(after['pending_choice'])

    def test_observation_preserves_choice_rng_and_counters(self):
        first = self.upgrade_choice()
        e = self.env
        snapshot = e.get_state()
        for _ in range(5):
            self.assertEqual(e.observe(), first)
        actual = e.step(Action('choose', 1))[0]
        e.set_state(snapshot)
        self.assertEqual(e.step(Action('choose', 1))[0], actual)

    def test_source_text_tokens_preserve_zero_and_markup(self):
        host=self.env.runtime.host
        host.strings['test/expression']='进度 ~A~/~B~<n/>~C~'
        host.call('TextExpressionSetToken','test/expression','A',0)
        host.call('TextExpressionSetToken','test/expression','B',3)
        host.call('TextExpressionSetToken','test/expression','C','<c val="00FF00">奖励</c>')
        self.assertEqual(host.call('TextExpressionAssemble','test/expression'),
                         '进度 0/3<n/><c val="00FF00">奖励</c>')

    def test_cancel_upgrade_refunds_as_described(self):
        before=self.upgrade_choice()
        after=self.env.step(Action('choice_button'))[0]
        self.assertEqual(after['gas'],before['gas']+1)
        self.assertEqual(after['board'][0]['upgrades'],[])
        self.assertIsNone(after['choice_view'])

    def test_task_display_follows_swap_and_snapshot_restore(self):
        e,r=self.env,self.env.runtime
        e._p('gv_card_templates_of_players_in_shop')[1]=1
        e.step(Action('buy',1))
        r.call('gf_EnterACardToABlankPosition',1,23,2,True)
        before=e.observe();snapshot=e.get_state()
        # Test the source-authorized target-selection path, not a fictitious
        # general shop swap command (the ordinary no-hero player has none).
        e._setp('gv_玩家已选择的卡牌',1)
        r.call('gf_开始交换位置',1)
        after=e.step(Action('position',2))[0]
        self.assertEqual(after['board'][1]['template_id'],before['board'][0]['template_id'])
        self.assertEqual(after['board'][1]['tasks'],before['board'][0]['tasks'])
        e.set_state(snapshot)
        self.assertEqual(e.observe(),before)
