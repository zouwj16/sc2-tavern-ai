import unittest
from sc2shop.rl.native_environment import NativeTrainingEnv
from sc2shop.native.state import Card, Unit, Action
from sc2shop.native.mechanics import ensure_egg
from sc2shop.native.power_buffs import golden_count
from sc2shop.native.upgrades import add
from tests.rule_data import requires_rule_data


@requires_rule_data
class GoldenPowerTests(unittest.TestCase):
    def setUp(self):
        self.env = NativeTrainingEnv(observation_encoding='structured-v2')
        self.env.reset(17)
        self.card = Card.from_template(self.env.rules.templates[2], 1)
        self.card.units, self.card.upgrades, self.card.rules = [Unit('Marine')]*10, [6], ()
        self.env.state.board[1] = self.card

    def test_gold_egg_miner_and_pseudo_gold(self):
        e, c = self.env, self.card
        self.assertAlmostEqual(e.card_power(c), 550)
        c.gold = True
        self.assertAlmostEqual(e.card_power(c), 600)
        egg = ensure_egg(e)[0]
        self.assertEqual(golden_count(e), 2)
        self.assertAlmostEqual(e.card_power(c), 650)
        fake = Card.from_template(e.rules.templates[3], 3)
        self.assertTrue(fake.gold)
        self.assertEqual(fake.identity, 8)
        e.state.board[3] = fake
        self.assertEqual(golden_count(e), 2)
        miner = Card.from_template(e.rules.templates[2], 4)
        e.state.board[4] = miner
        add(e, 4, 25)
        self.assertEqual(golden_count(e), 3)
        self.assertAlmostEqual(e.card_power(c), 700)
        e.state.board[egg] = None
        self.assertAlmostEqual(e.card_power(c), 650)

    def test_reward_for_gold_change_and_no_double_count(self):
        e, c = self.env, self.card
        c.gold = True
        c.upgrades = [6, 6, 2]
        self.assertAlmostEqual(e.card_power(c), 750 * 1.04)
        e.state.board[2] = Card.from_template(e.rules.templates[2], 2)
        add(e, 2, 25)
        before = e.power()
        reward = e.step(Action('sell', 2))[1]
        self.assertLess(e.power(), before)
        self.assertAlmostEqual(reward, (e.power()-before)/e.scale)
        e.state.round = 7
        e.step(Action('end_turn'))
        self.assertAlmostEqual(e.state.round_scores[7], 750 * 1.04)

    def test_explicit_exclusion(self):
        self.env.attribute_upgrades = frozenset({2})
        self.card.gold = True
        self.assertAlmostEqual(self.env.card_power(self.card), 500)
