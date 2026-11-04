"""Regression for the reported round-five Roach purchase / quest reward."""
import unittest

from sc2shop import Action, ShopEnv


class ReportedPurchaseTests(unittest.TestCase):
    def test_purchase_completes_quest_and_keeps_reward(self):
        env = ShopEnv(max_rounds=20)
        first, _ = env.reset(seed=7)
        self.assertEqual((first['round'], first['minerals'], first['gas']), (1, 3, 0))
        self.assertFalse(any(first['board']))
        actions = [Action('buy', 1)] + [Action('end_turn')] * 3 + [
            Action('upgrade_card', 1), Action('choose', 1),
            Action('buy', 1), Action('buy', 3), Action('end_turn')]
        for action in actions:
            env.step(action)
        before = env.observe()
        self.assertEqual(before['round'], 5)
        self.assertEqual(before['minerals'], 7)
        self.assertEqual([sum(c['units'].values()) for c in before['board'] if c], [25, 15, 6])
        self.assertEqual(before['shop'][0]['template_id'], 24)
        after, _, _, _, _ = env.step(Action('buy', 1))
        self.assertEqual(after['board'][3]['units'], {'Roach': 3, 'Baneling': 1})
        # Purchase costs 3; completing the entry quest refunds 1 mineral.
        # Skipping reward/progress along with the visual effect would yield 4.
        self.assertEqual(after['minerals'], 5)
        self.assertEqual([c['units'] for c in after['board'][:3]],
                         [c['units'] for c in before['board'][:3]])
        # The Reactor's entry counter advances; existing cards are not frozen
        # merely because their unit compositions stay the same on this step.
        self.assertEqual(before['board'][2]['state']['lv_customValue1']['7'], 1)
        self.assertEqual(after['board'][2]['state']['lv_customValue1']['7'], 2)
        self.assertEqual(env.steps, 10)
        state = env.get_state()
        expected = env.step(Action('end_turn'))[0]
        env.set_state(state)
        self.assertEqual(env.step(Action('end_turn'))[0], expected)
