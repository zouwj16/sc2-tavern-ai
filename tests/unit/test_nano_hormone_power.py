import unittest
from unittest.mock import patch

from sc2shop.rl.native_environment import NativeTrainingEnv
from sc2shop.native.state import Card, Unit
from sc2shop.native.scoring import CardStats, scoring_scope, context_for
from sc2shop.native.shield_melee import scene


class NanoHormoneTests(unittest.TestCase):
    def env(self, units, upgrades=(), coefficients=None):
        env=NativeTrainingEnv(observation_encoding='structured-v2',power_scoring_v7=True,
                              power_auras_v8=True,race_power_coefficients=coefficients)
        env.reset(17);env.state.board=[None]*8
        card=Card.from_template(env.rules.templates[2],1)
        card.units=units;card.upgrades=list(upgrades);card.rules=()
        env.state.board[1]=card
        return env,card

    def test_biological_and_nonbiological_halved_increment(self):
        for kind,ratio in [('Marine',1.15),('SiegeTank',1.075),('Immortal',1.075),('Pylon',1.075)]:
            env,card=self.env([Unit(kind)])
            before=env.power();card.upgrades=[10]
            self.assertAlmostEqual(env.power(),before*ratio)

    def test_mixed_card_phantoms_and_other_buffs(self):
        env,card=self.env([Unit('Marine'),Unit('Immortal'),Unit('SiegeTank',True)],[11],{'protoss':.6})
        before=env.power();marine=env.power_unit_values['Marine'];immortal=env.power_unit_values['Immortal']
        immortal *= scene(env)['coefficient']
        card.upgrades.append(10)
        # Remove only the new two-buff multiplier to check the drug increment.
        self.assertAlmostEqual(env.power()/1.02-before,.15*marine+.075*immortal)

    def test_stacking_and_explicit_exclusion(self):
        env,card=self.env([Unit('Immortal')])
        base=env.power();card.upgrades=[10,10]
        count=1 if env.rules.upgrades['10']['lv_不可叠加'] else 2
        concentration=1.02 if count==2 else 1.
        self.assertAlmostEqual(env.power(),base*(1+.075*count)*concentration)
        env.attribute_upgrades=frozenset();self.assertAlmostEqual(env.power(),base)

    def test_disabled_upgrade_never_scans_and_read_cache_expires(self):
        env,card=self.env([Unit('Immortal')])
        with patch.object(CardStats,'nonbiological_base',side_effect=AssertionError('unneeded scan')):
            env.power()
        card.upgrades=[10]
        with scoring_scope(env):
            stats=context_for(env).card(card)
            a=stats.nonbiological_base();self.assertEqual(stats.nonbiological_base(),a)
        card.units=[Unit('Marine')]
        with scoring_scope(env):self.assertEqual(context_for(env).card(card).nonbiological_base(),0)

    def test_structured_observation_and_game_state_unaffected(self):
        import copy
        env,card=self.env([Unit('Marine'),Unit('Immortal')],[10])
        before=copy.deepcopy(env.get_state()),env.rng.getstate()
        from tests.rule_data import exact
        with patch('sc2shop.rl.power_scoring.nano_hormone_discount',return_value=0):old_observation=env.observe()
        observation=env.observe();env.power()
        self.assertTrue(exact(old_observation,observation))
        self.assertEqual((env.get_state(),env.rng.getstate()),before)
        self.assertEqual(env.protocol['nano_hormone_nonbiological_multiplier'],.5)

    def test_kerrigan_health_base_is_not_diluted_by_nonbiological_units(self):
        env,card=self.env([Unit('KerriganChar'),Unit('Immortal')])
        env.state.positions['gv_献祭生命值'][1]=12000.
        base=env.power();nonbio=env.power_unit_values['Immortal']
        nonbio *= scene(env)['coefficient']
        card.upgrades=[10]
        self.assertAlmostEqual(env.power()-base,.15*(base-nonbio)+.075*nonbio)


if __name__=='__main__':unittest.main()
