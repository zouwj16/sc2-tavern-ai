import unittest
from sc2shop.native.hyperion_diminishing import factor, DiscountValues
from sc2shop.native.state import Card, Unit
from sc2shop.rl.native_environment import NativeTrainingEnv
from tests.rule_data import requires_rule_data


@requires_rule_data
class ArmyRewardLimitsTest(unittest.TestCase):
    def setUp(self):
        self.env = NativeTrainingEnv(power_scoring_v7=True, power_auras_v8=True, early_tavern_bonuses=(0,0,0))
        self.env.reset(0)
        self.env.state.hero = ''
        self.env.state.board = [None]*8
        self.env.live_reward_parameters = {'kerrigan_queen_bonus':15000}

    def card(self, slot, kind, count, upgrades=()):
        card = Card.from_template(self.env.rules.templates[2], slot)
        card.units = [Unit(kind) for _ in range(count)]
        card.upgrades = list(upgrades)
        self.env.state.board[slot] = card
        return card

    def power(self):
        self.env.invalidate_step_scores()
        return self.env.power()

    def test_hyperion_threshold_and_split_cards(self):
        unit = self.env.power_unit_values['SJHyperion']
        for n in (1,2,3,4,6,7,20):
            with self.subTest(n=n):
                self.env.state.board = [None]*8
                self.card(1,'SJHyperion',n)
                self.assertAlmostEqual(self.power(),unit*(min(3,n)+max(n-3,0)*.5))
                self.assertAlmostEqual(factor(n)*n,min(3,n)+max(n-3,0)*.5)
        self.env.state.board = [None]*8
        self.card(1,'SJHyperion',2); self.card(7,'SJHyperion',2)
        self.assertAlmostEqual(self.power(),unit*3.5)

    def test_phantoms_and_economic_table(self):
        card=self.card(1,'SJHyperion',3)
        card.units += [Unit('SJHyperion',phantom=True)]*10
        before=dict(self.env.rules.economic_unit_values)
        values=DiscountValues(self.env,self.env.power_unit_values)
        self.assertEqual(values['SJHyperion'],self.env.power_unit_values['SJHyperion'])
        self.assertEqual(values['Battlecruiser'],self.env.power_unit_values['Battlecruiser'])
        self.assertEqual(before,self.env.rules.economic_unit_values)

    def test_queen_bonus_once_within_and_across_cards(self):
        one=self.card(1,'KerriganChar',1)
        first=self.power()
        one.units.append(Unit('KerriganChar'))
        second=self.power()
        self.assertAlmostEqual(second,2*first-15000)
        one.units.pop();self.card(7,'KerriganChar',1)
        self.assertAlmostEqual(self.power(),second)

    def test_later_queen_upgrade_does_not_multiply_bonus(self):
        from sc2shop.native.scoring import ScoreContext
        first=self.card(1,'KerriganChar',1)
        later=self.card(7,'KerriganChar',1,(8,9,24))
        context=ScoreContext(self.env)
        self.assertEqual(context.queen_bonus_for(first),15000)
        self.assertEqual(context.queen_bonus_for(later),0)
        first.units[0].phantom=True
        context=ScoreContext(self.env)
        self.assertEqual(context.queen_bonus_for(first),0)
        self.assertEqual(context.queen_bonus_for(later),15000)


if __name__ == '__main__': unittest.main()
