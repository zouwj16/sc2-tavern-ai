import unittest

from sc2shop.native.observation_base_power import card_base_power
from sc2shop.native.race_power import weighted_values
from sc2shop.native.rules import load_rules
from sc2shop.native.state import Card, Unit
from tests.rule_data import requires_rule_data


@requires_rule_data
class VikingPowerTests(unittest.TestCase):
    def test_explicit_reward_overrides_preserve_economy_and_elite_vikings(self):
        rules = load_rules()
        changed = {name for name, value in rules.reward_unit_values.items()
                   if value != rules.unit_value(name)}
        self.assertEqual(changed, {'VikingFighter', 'VikingAssault', 'SiegeTank', 'SiegeTankSieged',
                                  'Goliath', 'Goliath2', 'WarPig', 'MengskMarauder', 'TaurenSpaceMarine', 'RaynorCommando',
                                  'TempestPurifier','VoidRayShakuras','Archon3',
                                  'LurkerMP','LurkerMPBurrowed','Lurker','LurkerBurrowed','Viper','Infestor',
                                  'Liberator','LiberatorAG','DuskWing','Battlecruiser','Battlecruiser2',
                                  'Spectre','Queen','MutaliskViper'})
        for name in ('VikingFighter', 'VikingAssault'):
            self.assertEqual(rules.reward_unit_values[name], 125)
            self.assertEqual(rules.unit_value(name), 200)
            self.assertEqual((rules.units[name]['minerals'], rules.units[name]['gas']), (125, 75))
        for name, expected in [('MengskVikingFighter', 800), ('MengskVikingAssault', 800),
                               ('HelsAngelFighter', 275), ('HelsAngelAssault', 275)]:
            self.assertEqual(rules.reward_unit_values[name], expected)

    def test_reward_overrides_do_not_change_observations_or_economy(self):
        rules=load_rules()
        for name,base,reward in [('SiegeTank',275,375),('SiegeTankSieged',275,375),
                ('Goliath',200,250),('Goliath2',200,250),('WarPig',125,175),
                ('MengskMarauder',250,350),('TaurenSpaceMarine',550,600),
                ('RaynorCommando',650,1000),('Raynor01',800,800),('TempestPurifier',600,900),
                ('VoidRayShakuras',550,600),('Archon3',650,700),('StalkerPurifier',250,250),
                ('LurkerMP',300,500),('LurkerMPBurrowed',300,500),
                ('Lurker',300,500),('LurkerBurrowed',300,500),('Viper',400,1000),('Infestor',250,1000),('Queen',175,100),
                ('Liberator',275,400),('LiberatorAG',275,400),('DuskWing',350,500),
                ('Battlecruiser',700,600),('Battlecruiser2',700,600),
                ('DarkTemplar',250,250),('DarkTemplarShakuras',250,250),('DarkTemplarAiur',375,375),
                ('Spectre',275,500),
                ('OpsLiberator',750,750),('OpsLiberatorAG',750,750)]:
            card=Card.from_template(rules.templates[2]);card.units=[Unit(name),Unit(name,phantom=True)];card.upgrades=[]
            self.assertEqual(card_base_power(rules,card),base)
            self.assertEqual(rules.unit_value(name),base)
            self.assertEqual(card.power(rules,frozenset()),base)
            self.assertEqual(card.power(rules,frozenset(),unit_values=rules.reward_unit_values),reward)

    def test_observation_scoring_upgrades_and_race_weights(self):
        rules = load_rules()
        for name in ('VikingFighter', 'VikingAssault'):
            card = Card.from_template(rules.templates[2])
            card.units = [Unit(name), Unit(name), Unit(name, phantom=True)]
            card.upgrades = [1, 2]
            self.assertEqual(card_base_power(rules, card), 400)
            self.assertEqual(card.power(rules, frozenset({1, 2})), 480)
            self.assertEqual(card.power(rules, frozenset({1, 2}), unit_values=rules.reward_unit_values), 300)
            values = weighted_values((.5, 1., 1., 1., 1., 1.))
            self.assertEqual(card.power(rules, frozenset({1, 2}), unit_values=values), 150)


if __name__ == '__main__':
    unittest.main()
