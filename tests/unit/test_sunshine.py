import copy
import json
from pathlib import Path
import unittest
from dataclasses import replace
from unittest.mock import patch

from sc2shop.native import sunshine
from sc2shop.native.combat_power import final_power, raw_power
from sc2shop.native.scoring import CardStats, scoring_scope
from sc2shop.native.state import Action, Card, Unit
from sc2shop.rl.native_environment import NativeTrainingEnv
from sc2shop.rl.power_scoring import selected_upgrade_bonus
from tests.rule_data import exact
from tests.rule_data import requires_rule_data


class CurveTests(unittest.TestCase):
    def test_anchors_interpolation_clamps_and_continuity(self):
        for health, expected in [(-1,0),(0,0),(50,0),(225,.05),(400,.1),
                                 (700,.15),(1000,.2),(2000,.25),(3000,.3),(1e9,.3)]:
            with self.subTest(health=health):self.assertAlmostEqual(sunshine.coefficient(health),expected)
        for health in (50,400,1000,3000):
            self.assertLess(abs(sunshine.coefficient(health+1e-6)-sunshine.coefficient(health-1e-6)),1e-8)


@requires_rule_data
class SunshineTests(unittest.TestCase):
    def setUp(self):
        self.env=NativeTrainingEnv(observation_encoding='structured-v2',power_scoring_v7=True,power_auras_v8=True,hero='雷诺')
        self.env.reset(17);self.env.state.hero='雷诺';self.env.state.board=[None]*8
        self.card=self.install(['Marine'],[28])

    def install(self,kinds,upgrades,slot=1):
        card=Card.from_template(self.env.rules.templates[2],slot)
        card.units=[Unit(k) for k in kinds];card.upgrades=list(upgrades);card.rules=()
        self.env.state.board[slot]=card
        return card

    def read(self):
        with scoring_scope(self.env) as ctx:
            stats=ctx.card(self.card)
            return stats.sunshine_coefficient, selected_upgrade_bonus(self.env,self.card), stats.concentration_multiplier

    def health(self,kind):
        with scoring_scope(self.env) as ctx:return sunshine.max_vitals(ctx.card(self.card),kind)

    def catalog(self,kind,**changes):
        rules=self.env.rules
        units=dict(rules.economy['units']);units[kind]=dict(units[kind],**changes)
        return patch.object(self.env,'rules',replace(rules,economy=dict(rules.economy,units=units)))

    def test_single_unit_power_gets_one_bonus_on_both_paths(self):
        for v7 in (False,True):
            self.env.power_scoring_v7=v7
            for life,expected in [(50,0),(400,.1),(1000,.2),(3000,.3)]:
                with self.catalog('Marine',life_max=life):
                    self.assertAlmostEqual(self.read()[0],expected)
                    self.assertAlmostEqual(self.env.card_power(self.card),50*(1+expected))
                    self.assertAlmostEqual(final_power(self.env),self.env.power())

    def test_mixed_units_weight_by_value_not_total_card_health_or_phantoms(self):
        self.card.units=[Unit('Marine')]*99+[Unit('Ultralisk'),Unit('Ultralisk',True),Unit('Pylon')]
        with scoring_scope(self.env) as ctx:
            stats=ctx.card(self.card)
            weights=stats.unit_values
            expected=weights['Ultralisk']*sunshine.coefficient(500)/(99*weights['Marine']+weights['Ultralisk'])
            self.assertAlmostEqual(stats.sunshine_coefficient,expected)
            self.assertLess(stats.sunshine_coefficient,.02)
        self.card.units=[Unit('Marine')]*1000
        self.assertEqual(self.read()[0],0.)

    def test_physical_health_stacks_add_before_roach_final_multiplier(self):
        self.env.state.hero='蟑螂';self.card.gold=True;self.card.custom2=3
        self.card.upgrades=[28,13,30,39,6,6,7,12]
        with self.catalog('Marine',life_max=200,shields_max=50):
            # 100 + 40 + 20 + 30 + 40 gold - 20 glass + 6 promotion = 216%.
            self.assertEqual(self.health('Marine'),(604,151))
            self.assertAlmostEqual(self.read()[0],sunshine.coefficient(755))

    def test_forge_keeps_lifted_ground_units_and_applies_to_life_and_shields(self):
        self.env.state.hero='锻炉';self.env.state.hero_state['forge_points']=100
        self.card=self.install(['Stalker','VikingFighter'],[28])
        self.assertEqual(self.health('Stalker'),(120,120))
        data=self.env.rules.economy['units']['VikingFighter']
        self.assertEqual(self.health('VikingFighter'),(int(data['life_max']),int(data['shields_max'])))
        self.card.upgrades.append(5)
        self.assertEqual(self.health('Stalker'),(120,120))
        self.card=self.install(['Colossus'],[28,5])
        base=self.env.rules.economy['units']['Colossus']
        self.assertEqual(self.health('Colossus'),(int(base['life_max']*1.5),int(base['shields_max']*1.5)))

    def test_queen_uses_real_sacrificed_health_before_rewards_soft_caps(self):
        for kind in ('KerriganGhostLab','KerriganChar'):
            self.card=self.install([kind],[28])
            self.env.state.positions['gv_献祭生命值'][1]=2999.
            self.env.live_reward_parameters=dict(kerrigan_health_soft_cap=50,kerrigan_health_excess_coefficient=.01,
                                                 kerrigan_queen_bonus=15000)
            self.assertEqual(self.health(kind),(3000,0))
            self.assertAlmostEqual(self.read()[0],.3)
            self.env.state.positions['gv_献祭生命值'][1]=399.
            self.assertEqual(self.health(kind),(400,0))
            self.assertAlmostEqual(self.read()[0],.1)
        self.card.upgrades.append(13);self.env.state.hero='蟑螂'
        self.assertEqual(self.health('KerriganChar'),(784,0))

    def test_tactical_gold_and_hero_bonuses_can_make_low_life_sunshine_effective(self):
        self.assertEqual(self.read()[2],1.)
        self.card.upgrades=[17,28]
        self.assertEqual(self.read()[2],1.)
        self.env.state.hero='蟑螂'
        self.assertEqual(self.health('Marine'),(63,0))
        self.assertEqual(self.read()[2],1.02)
        self.env.state.hero='雷诺';self.card.upgrades=[28,7]
        self.assertEqual(self.health('Marine'),(45,0))  # ranged tactical is range only
        self.card.units=[Unit('Zealot')]
        self.assertEqual(self.health('Zealot'),(120,60))

    def test_pair_is_preserved_once_and_zero_independent_layers_do_not_fill_slots(self):
        self.card.upgrades=[27,28]
        with patch('sc2shop.native.sunshine.weighted_coefficient',side_effect=AssertionError('fully paired')):
            with scoring_scope(self.env) as ctx:
                self.assertEqual(selected_upgrade_bonus(self.env,self.card),.25)
                self.assertEqual(ctx.card(self.card).concentration_multiplier,1.02)
        self.card.upgrades=[27,28,28]
        self.assertEqual(self.read()[1:],(.25,1.02))
        self.card.units=[Unit('Ultralisk')]
        coef,bonus,factor=self.read()
        self.assertAlmostEqual(bonus,.25+coef);self.assertEqual(factor,1.04)
        self.card.upgrades=[27,27,28,28]
        self.assertEqual(self.read()[1],.5)

    def test_tank_keeps_no_drain_exception_without_paying_sunshine_twice(self):
        self.env.state.hero='攻城坦克';self.card.upgrades=[27,28]
        self.assertEqual(self.read()[1:],(.25,1.))
        self.card.units=[Unit('Ultralisk')]
        coef,bonus,factor=self.read()
        self.assertAlmostEqual(bonus,.25+coef);self.assertEqual(factor,1.02)
        self.card.upgrades += [12,13]
        self.assertEqual(self.health('Ultralisk'),(700,0))  # Tank glass has no health penalty

    def test_projection_promotion_and_fixed_shields_enter_vitals_not_extra_reward(self):
        self.card=self.install(['Stalker'],[28,19]);self.card.unit_type3=1;self.card.custom6=1;self.card.custom2=8
        self.install(['Pylon'],[],2)
        # +15% projection +16% promotion; charge 5 fixed shields, after percentages.
        self.assertEqual(self.health('Stalker'),(104,109))
        self.install(['ZeratulVoidAiur01'],[],3)
        self.assertEqual(self.health('Stalker'),(104,109))  # this unit is not a Zeratul target
        self.card.units=[Unit('Zealot')]
        self.assertEqual(self.health('Zealot'),(131,120))
        self.card=self.install(['KerriganChar'],[28]);self.card.unit_type3=1;self.card.custom6=9
        self.env.state.board[3]=None;self.env.state.positions['gv_献祭生命值'][1]=399.
        self.assertEqual(self.health('KerriganChar'),(400,0))  # queen projection is not extra max life

    def test_disabled_rewards_do_not_remove_physical_health_and_disabled_sunshine_is_zero(self):
        self.card.upgrades=[13,28]
        self.env.attribute_upgrades=frozenset((28,))
        self.assertEqual(self.health('Marine'),(63,0));self.assertGreater(self.read()[1],0.)
        self.env.attribute_upgrades=frozenset((13,))
        with patch('sc2shop.native.sunshine.weighted_coefficient',side_effect=AssertionError('disabled')):
            with scoring_scope(self.env):self.assertEqual(selected_upgrade_bonus(self.env,self.card),0.)

    def test_cache_calculates_health_once_per_kind_and_expires_with_score_read(self):
        self.card.units=[Unit('Marine')]*300+[Unit('Stalker')]*300
        self.card.upgrades=[28,17,13]
        with patch('sc2shop.native.sunshine.max_vitals',wraps=sunshine.max_vitals) as calculate:
            with scoring_scope(self.env) as ctx:
                a=ctx.card(self.card).sunshine_coefficient
                self.assertEqual(ctx.card(self.card).sunshine_coefficient,a)
                selected_upgrade_bonus(self.env,self.card);ctx.card(self.card).concentration_multiplier
            self.assertEqual(calculate.call_count,2)
        self.card.upgrades.append(39)
        self.assertGreater(self.read()[0],a)
        self.card.upgrades=[17]
        with patch('sc2shop.native.sunshine.parameters',side_effect=AssertionError('no sunshine')):self.env.power()

    def test_health_limits_do_not_apply_queen_reward_bonus_as_life(self):
        self.card=self.install(['KerriganChar'],[28]);self.env.state.positions['gv_献祭生命值'][1]=0
        self.assertEqual(self.read()[0],0.)
        self.card=self.install(['Marine'],[28]+[12]*10)
        self.assertEqual(self.health('Marine'),(1,0));self.assertEqual(self.read()[0],0.)

    def test_roach_static_curve_keeps_integer_rounding_and_final_clamps(self):
        self.env.state.hero='蟑螂'
        for life,shields in [(-10,0),(.9,.9),(50,25),(400.9,50.9),(500000,500000),(900000,900000)]:
            with self.subTest(life=life,shields=shields), self.catalog('Marine',life_max=life,shields_max=shields):
                expected=(min(500000,max(1,int(life+0.)*14//10)),
                          min(500000,max(1,int(shields)*14//10)) if int(shields)>0 else 0)
                self.assertEqual(self.health('Marine'),expected)
                self.assertEqual(self.read()[0],sunshine.coefficient(sum(expected)))

    def test_shared_health_cache_separates_card_health_inputs_and_expires(self):
        self.env.state.hero='锻炉';self.env.state.hero_state['forge_points']=100
        self.card=self.install(['KerriganChar','Stalker'],[28,19,13])
        other=self.install(['KerriganChar','Stalker'],[28,19,13],2)
        self.env.state.positions['gv_献祭生命值'][1]=399.
        self.env.state.positions['gv_献祭生命值'][2]=999.
        with scoring_scope(self.env) as ctx:
            a=sunshine.max_vitals(ctx.card(self.card),'KerriganChar')
            b=sunshine.max_vitals(ctx.card(other),'KerriganChar')
            self.assertNotEqual(a,b)
        self.env.state.positions['gv_献祭生命值'][1]=1999.
        self.assertNotEqual(self.health('KerriganChar'),a)

    def test_full_game_changes_rewards_only_not_observations_economy_or_rng(self):
        self.card=self.install(['Marine','Ultralisk'],[28,28,27]);self.env.state.choices.clear()
        reference=NativeTrainingEnv(observation_encoding='structured-v2',power_scoring_v7=True,power_auras_v8=True,hero='雷诺')
        reference.reset(17);reference.set_state(self.env.get_state())
        old_total=new_total=0.
        for _ in range(15):
            with patch.object(CardStats,'sunshine_coefficient',.1), \
                 patch('sc2shop.native.sunshine.effective_layers',side_effect=lambda s:s.upgrade_counts.get(28,0)):
                old=reference.step(Action('end_turn'))
            new=self.env.step(Action('end_turn'));old_total+=old[1];new_total+=new[1]
            self.assertTrue(exact(old[0],new[0]));self.assertEqual(old[2:4],new[2:4])
            self.assertEqual(reference.legal_actions(),self.env.legal_actions())
            self.assertEqual(reference.rng.getstate(),self.env.rng.getstate())
            self.assertEqual(reference.pool.snapshot(),self.env.pool.snapshot())
            a,b=copy.deepcopy(reference.state),copy.deepcopy(self.env.state)
            a.round_scores=b.round_scores={};self.assertEqual(a,b)
            self.assertEqual(raw_power(reference),raw_power(self.env))
        self.assertNotEqual(old_total,new_total)

    def test_future_ppo_and_distillation_defaults_include_curve(self):
        from sc2shop.distillation.environment import load_environment
        from sc2shop.rl.config import env_config
        from sc2shop.rl.backends import make_environment
        root=Path(__file__).resolve().parents[2]
        for name in ['ppo.json','distill_environment.json']:
            value=json.loads((root/'configs/training'/name).read_text('utf8'))
            config=value['config'] if 'config' in value else load_environment(root, 'configs/training/'+name)
            env=make_environment(env_config(config))
            self.assertEqual(env.protocol['sunshine']['version'],sunshine.PROTOCOL)
            self.assertEqual(env.protocol['sunshine']['points'],[list(p) for p in sunshine.POINTS])
