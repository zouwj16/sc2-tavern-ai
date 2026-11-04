import unittest
from types import SimpleNamespace

from sc2shop.native.state import Unit
from sc2shop.native.upgrades import sacrifice


class SacrificeSurvivorTests(unittest.TestCase):
    def environment(self, kinds):
        costs = {'MarineWarfield': 0, 'Marine': 50, 'Medivac': 100}
        card = SimpleNamespace(units=[Unit(kind, False) for kind in kinds])
        positions = {'gv_献祭卡牌额外资源': [0.], 'gv_献祭生命值': [0.]}
        rules = SimpleNamespace(
            units={kind: {'minerals': value, 'gas': 0} for kind, value in costs.items()},
            economy={'units': {kind: {'terrazine': 0, 'special': False,
                                     'life_max': 100, 'shields_max': 0} for kind in costs}})
        return SimpleNamespace(state=SimpleNamespace(board=[card], positions=positions), rules=rules)

    def test_no_eligible_survivor_keeps_units_and_bonus(self):
        for kinds in ([], ['MarineWarfield'], ['Medivac'], ['MarineWarfield', 'Medivac']):
            with self.subTest(kinds=kinds):
                env = self.environment(kinds)
                sacrifice(env, 0)
                self.assertEqual([u.type for u in env.state.board[0].units], kinds)
                self.assertEqual(env.state.positions['gv_献祭生命值'], [0.])
                self.assertEqual(env.state.positions['gv_献祭卡牌额外资源'], [0.])

    def test_zero_cost_unit_can_feed_a_later_eligible_survivor(self):
        env = self.environment(['MarineWarfield', 'Marine'])
        sacrifice(env, 0)
        self.assertEqual([u.type for u in env.state.board[0].units], ['Marine'])
        self.assertEqual(env.state.positions['gv_献祭生命值'], [150.])


if __name__ == '__main__':
    unittest.main()
