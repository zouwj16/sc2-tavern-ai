"""The requested 100-action production configuration and actual settlement."""
from dataclasses import replace
import unittest

from sc2shop.native.environment import NativeEconomy
from sc2shop.rl.backends import make_environment
from sc2shop.rl.config import DEFAULTS, env_config


class Training13513ConfigTests(unittest.TestCase):
    def test_requested_100th_action_settles_real_round_effects(self):
        # Reward and action-rule features off: steps must match the raw economy.
        configuration = dict(DEFAULTS, backend='native', turn_action_limit=100, max_steps=10000,
                             auxiliary_target_mask=True, action_hygiene=False, freeze_purchase_commitment=False,
                             freeze_end_turn=False, round_score_weights=None, early_tavern_bonuses=None,
                             power_scoring_v7=False, power_auras_v8=False, weights=[1]*9, scale=10000)
        trained = make_environment(env_config(configuration))
        original = NativeEconomy(max_steps=10000)
        for env in (trained, original):
            env.reset(17)
            env._enter_card(23, 1)
        for _ in range(99):
            actual = trained.step(3)
            expected = original.step(3)
            self.assertEqual(actual[1:4], expected[1:4])
        self.assertEqual(trained.state.round, 1)
        actual = trained.step(3)
        last = original.step(3)
        settled = original.step(0)
        self.assertEqual(actual[1], last[1]+settled[1])
        self.assertEqual((trained.state.round, trained.steps, trained.turn_steps), (2, 100, 0))
        self.assertTrue(actual[4]['forced_end_turn'])
        self.assertEqual(trained.state, replace(original.state, steps=trained.steps, trace=trained.state.trace))
        self.assertEqual(trained.rng.getstate(), original.rng.getstate())
        self.assertEqual(trained.pool.snapshot(), original.pool.snapshot())
        replay = trained.replay_state()
        restored = make_environment(env_config(configuration))
        restored.restore_replay(replay)
        self.assertEqual(restored.get_state(), trained.get_state())


if __name__ == '__main__':
    unittest.main()
