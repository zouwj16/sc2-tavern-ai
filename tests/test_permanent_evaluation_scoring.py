from copy import deepcopy
import unittest
import tempfile
import json
from pathlib import Path

from sc2shop.rl.evaluation_pool import formal_pool
from sc2shop.native.crowd_diminishing import enabled_kinds
from sc2shop.rl.evaluation_scoring import PARAMETERS, PROTOCOL


class PermanentEvaluationScoringTest(unittest.TestCase):
    def test_online_distillation_can_load_a_frozen_formal_snapshot(self):
        from sc2shop.distillation.environment import load_formal_environment
        from sc2shop.native.live_rules import validate_effective
        from sc2shop.native.rules import load_rules
        from sc2shop.rl.live_environment import LiveTrainingEnv
        root = Path(__file__).resolve().parents[1]
        source = root/'configs/training/distill_environment.json'
        before = source.read_bytes()
        profile = load_formal_environment(root, 'configs/training/distill_environment.json')
        self.assertEqual(formal_pool(profile), profile)
        live = profile['live_rules_effective']
        self.assertEqual(validate_effective(live, load_rules()), live)
        self.assertEqual(live['pool_copies'], {'128': 0})
        # The first full teacher evaluation constructs this reporting environment.
        # Previously the online trainer cleared pool_copies with the old digest.
        env = LiveTrainingEnv(live_rules_effective=live)
        env.reset(17)
        self.assertEqual(env.pool_copies[128], 0)
        self.assertEqual(source.read_bytes(), before)

    def test_training_overrides_do_not_change_evaluation_standard(self):
        config = {'banned_cards': [48], 'live_rules_effective': {
            'reward_values': {'HybridGeneral': 1600, 'InfestedTerranCampaignElite': 250},
            'permanent_values': {'HybridGeneral': 1600},
            'reward_parameters': {'kerrigan_queen_bonus': 25000, 'kerrigan_health_soft_cap': 20000},
            'permanent_reward_parameters': {'kerrigan_queen_bonus': 25000},
            'pool_copies': {'48': 10}, 'round_score_weights': [0.1] * 15}}
        before = deepcopy(config)
        result = formal_pool(config)
        live = result['live_rules_effective']
        self.assertEqual(config, before)
        self.assertEqual(result, formal_pool(result))
        self.assertEqual(live['pool_copies'], {'128': 0})
        self.assertEqual(live['reward_values']['HybridGeneral'], 2000)
        self.assertEqual(live['permanent_values']['HybridGeneral'], 2000)
        self.assertEqual(live['reward_values']['InfestedTerranCampaignElite'], 250)
        for key in ('reward_parameters', 'permanent_reward_parameters'):
            for name, value in PARAMETERS.items():
                self.assertEqual(live[key][name], value)
            kinds = enabled_kinds(live[key])
            for unit in ('HunterKiller', 'Ravager2', 'Stalker', 'StalkerPurifier'):
                self.assertNotIn(unit, kinds)
            self.assertIn('Hydralisk', kinds)
        self.assertEqual(live['reward_parameters']['kerrigan_health_soft_cap'], 20000)
        self.assertEqual(result['evaluation_scoring_protocol'], PROTOCOL)

    def test_evaluation_without_live_plan_gets_standard(self):
        result = formal_pool({})
        self.assertEqual(result['live_rules_effective']['permanent_values']['HybridGeneral'], 2000)
        self.assertEqual(result['live_rules_effective']['reward_parameters']['kerrigan_queen_bonus'], 15000)

    def test_live_round_weights_override_stale_config_for_gpu_and_reporting(self):
        from sc2shop.native.live_rules import empty_plan, normalize, effective
        from sc2shop.native.rules import load_rules
        from sc2shop.gpu.evaluation import device_options
        plan = empty_plan()
        plan['permanent']['round_score_weights'] = [.2] * 15
        live, _ = effective(normalize(plan, load_rules()), 0, load_rules())
        config = dict(live_rules_effective=live, round_score_weights=[.1] * 15,
                      scale=10000, turn_action_limit=100, freeze_end_turn=True)
        expected = [.2] * 13 + [.4 / 3] * 3
        self.assertEqual(device_options(config)['round_score_weights'], expected)
        profile = formal_pool(config)
        self.assertEqual(profile['round_score_weights'], expected)
        self.assertEqual(config['round_score_weights'], [.1] * 15)

    def test_hot_plan_is_read_at_each_event_and_leaves_training_untouched(self):
        from sc2shop.rl.evaluation_scoring import evaluation_profile
        from sc2shop.native.live_rules import empty_plan
        training = {'round_score_weights': [0.1] * 15}
        with tempfile.TemporaryDirectory() as folder:
            initial = evaluation_profile(training, folder)
            plan = empty_plan()
            plan['revision'] = 1
            plan['permanent']['unit_values'] = {'HybridGeneral': 2300}
            plan['permanent']['reward_parameters'] = {'kerrigan_queen_bonus': 17000}
            Path(folder, 'evaluation_rules.json').write_text(json.dumps(plan), encoding='utf8')
            updated = evaluation_profile(training, folder)
            from sc2shop.native.live_rules import validate_effective
            from sc2shop.native.rules import load_rules
            self.assertEqual(validate_effective(updated['live_rules_effective'],load_rules()),updated['live_rules_effective'])
            self.assertEqual(updated['evaluation_plan_revision'],1)
            self.assertEqual(updated['live_rules_effective']['reward_values']['HybridGeneral'], 2300)
            self.assertEqual(updated['live_rules_effective']['permanent_reward_parameters']['kerrigan_queen_bonus'], 17000)
            self.assertEqual(initial['live_rules_effective']['reward_values']['HybridGeneral'], 2000)
            self.assertNotEqual(initial['live_rules_effective']['revision'], updated['live_rules_effective']['revision'])
            self.assertEqual(training, {'round_score_weights': [0.1] * 15})


if __name__ == '__main__':
    unittest.main()
