"""Real auxiliary-card target selection and retained projection events."""
import unittest
from unittest.mock import patch

from sc2shop import Action, InvalidAction, ShopEnv


class EffectTargetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = ShopEnv(max_rounds=15)
        cls.env.reset(seed=7)
        cls.initial = cls.env.get_state()

    def setUp(self):
        self.env.set_state(self.initial)

    def prepare(self):
        r = self.env.runtime
        r.call('gf_EnterACardToABlankPosition', 1, 1, 1, True)
        before = self.env.observe()['board'][0]
        r.call('gf_EnterACardToABlankPosition', 1, 109, 2, True)
        return before

    def test_auxiliary_card_requires_target_and_applies_effect(self):
        before = self.prepare()
        self.assertTrue(self.env.observe()['effect_target_pending'])
        self.assertEqual(set(self.env.legal_actions()),
                         {Action('position', 1), Action('choice_button')})
        with self.assertRaises(InvalidAction):
            self.env.step(Action('end_turn'))
        with self.assertRaises(InvalidAction):
            self.env.step(Action('position', 7))
        after = self.env.step(Action('position', 1))[0]
        self.assertFalse(after['position_pending'])
        self.assertNotEqual(after['board'][0]['race'], before['race'])
        self.assertIn(Action('end_turn'), self.env.legal_actions())

    def test_cancel_preserves_target_and_unblocks_shop(self):
        before = self.prepare()
        after = self.env.step(Action('choice_button'))[0]
        self.assertFalse(after['effect_target_pending'])
        self.assertEqual(after['board'][0]['race'], before['race'])
        self.assertEqual(after['board'][0]['units'], before['units'])
        self.assertIn(Action('end_turn'), self.env.legal_actions())

    def test_pending_target_snapshot_restores_buttons_and_effect(self):
        self.prepare()
        saved = self.env.get_state()
        expected = self.env.step(Action('position', 1))[0]
        self.env.set_state(saved)
        self.assertEqual(self.env.step(Action('position', 1))[0], expected)

    def test_projection_animation_keeps_gameplay_event(self):
        r = self.env.runtime
        calls = []
        event = r.name('gf_卡牌自身虚空投影层数变更特效检验')
        with patch.dict(r.vm.overrides, {event: lambda p, c: calls.append((p, c))}):
            r.call('gf_虚空投影层数增加特效', 1, 2)
            r.call('gf_虚空投影层数减少特效', 1, 3)
        self.assertEqual(calls, [(1, 2), (1, 3)])

    def test_auxiliary_without_receiver_does_not_block(self):
        self.env.runtime.call('gf_EnterACardToABlankPosition', 1, 109, 1, True)
        self.assertFalse(self.env.observe()['effect_target_pending'])
        self.assertIn(Action('end_turn'), self.env.legal_actions())
