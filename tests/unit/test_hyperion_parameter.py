import unittest
from copy import deepcopy

from sc2shop.native.hyperion_diminishing import factor
from sc2shop.native.live_rules import empty_plan, normalize, effective
from sc2shop.native.rules import load_rules
from sc2shop.native.state import Card, Unit
from sc2shop.rl.live_environment import LiveTrainingEnv
from sc2shop.rl.evaluation_pool import formal_pool


class HyperionParameterTest(unittest.TestCase):
    def make_env(self, threshold):
        plan=empty_plan();plan['permanent']['reward_parameters']['hyperion_full_count']=threshold
        live,_=effective(normalize(plan,load_rules()),0,load_rules())
        env=LiveTrainingEnv(live_rules_effective=live,power_scoring_v7=True,power_auras_v8=True)
        env.reset(0);env.state.hero='';env.state.board=[None]*8
        return env,live

    def card(self,env,slot,count):
        c=Card.from_template(env.rules.templates[2],slot);c.units=[Unit('SJHyperion') for _ in range(count)]
        env.state.board[slot]=c;env.invalidate_step_scores();return c

    def test_two_full_then_half_and_default_three(self):
        for n in [0,1,2,3,4,8,20]:
            self.assertEqual(factor(n,2)*n,min(n,2)+.5*max(n-2,0))
            self.assertEqual(factor(n)*n,min(n,1)+.5*max(n-1,0))

    def test_native_split_cards_phantoms_and_economy_unchanged(self):
        env,_=self.make_env(2);before=dict(env.rules.economic_unit_values)
        a=self.card(env,1,2);self.card(env,7,2)
        a.units += [Unit('SJHyperion',phantom=True)]*9
        self.assertAlmostEqual(env.power(),3*env.power_unit_values['SJHyperion'])
        self.assertEqual(dict(env.rules.economic_unit_values),before)

    def test_native_public_context_uses_its_own_threshold(self):
        from sc2shop.native.scoring import ScoreContext
        env,_=self.make_env(2);self.card(env,1,4)
        env.live_public_reward_parameters={'hyperion_full_count':3}
        reward=ScoreContext(env);public=ScoreContext(env,env.public_unit_values)
        self.assertEqual(reward.unit_values.kept,.75)
        self.assertEqual(public.unit_values.kept,.875)

    def test_formal_evaluation_keeps_common_threshold_without_mutating_training(self):
        _,live=self.make_env(2);training=dict(live_rules_effective=live);before=deepcopy(training)
        evaluation=formal_pool(training)
        self.assertEqual(evaluation['live_rules_effective']['reward_parameters']['hyperion_full_count'],1)
        self.assertEqual(training,before)

    def test_invalid_thresholds_rejected(self):
        for value in [-1,2.5,True,1001]:
            plan=empty_plan();plan['permanent']['reward_parameters']['hyperion_full_count']=value
            with self.subTest(value=value),self.assertRaises(ValueError):normalize(plan,load_rules())


if __name__=='__main__':unittest.main()
