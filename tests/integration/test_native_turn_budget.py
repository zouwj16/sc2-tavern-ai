"""Real training transitions at the turn cap, modal resolution and mask repair."""
from dataclasses import replace
import json
import random
import unittest
from unittest.mock import patch

import numpy as np

from sc2shop.rl.native_environment import NativeTrainingEnv, TrainingSnapshot
from sc2shop.rl.native_snapshot import encode, decode
from sc2shop.rl.sampling.vector import Slot
from sc2shop.rl.config import DEFAULTS, env_config
from sc2shop.native.environment import NativeEconomy
from sc2shop.native.state import Action, InvalidAction, CardChoice, TargetRequest, TargetKind


class NativeTurnBudgetTests(unittest.TestCase):
    def compare_observations(self, a, b, mask=True):
        self.assertEqual(set(a), set(b))
        for key in a:
            if key == 'mask' and not mask:
                continue
            if key == 'sequences':
                for x, y in zip(a[key], b[key]):
                    np.testing.assert_array_equal(x, y)
            else:
                np.testing.assert_array_equal(a[key], b[key])

    def test_200th_action_settles_normal_events_rewards_rng_and_pool(self):
        env = NativeTrainingEnv()
        old = NativeEconomy(max_steps=10000)
        env.reset(17); old.reset(17)
        # A real board gives round events and nonzero potential/score changes.
        for game in (env, old):
            template = next(t.id for t in game.rules.templates.values() if t.identity != 3 and t.id in game.pool.remaining)
            game._enter_card(template, 1)
        for _ in range(199):
            actual = env.step(3)
            expected = old.step(3)
            self.assertEqual(actual[1:4], expected[1:4])
        self.assertEqual(env.state.round, 1)
        actual = env.step(3)
        last = old.step(3)
        settled = old.step(0)
        self.assertEqual(actual[1], last[1]+settled[1])
        self.assertEqual(env.state.round, 2)
        self.assertEqual(env.steps, 200)
        self.assertEqual(env.turn_steps, 0)
        self.assertTrue(actual[4]['forced_end_turn'])
        self.assertEqual(env.rng.getstate(), old.rng.getstate())
        self.assertEqual(env.pool.snapshot(), old.pool.snapshot())
        # The only game-state difference is the number of actual agent steps.
        expected_state = replace(old.state, steps=env.steps, trace=env.state.trace)
        self.assertEqual(env.state, expected_state)
        old.state = expected_state
        self.compare_observations(actual[0], old.observe(), mask=False)

    def test_3000_actions_finish_all_15_turns_without_old_2000_episode_failure(self):
        env = NativeTrainingEnv()
        env.reset(17)
        for index in range(3000):
            _, _, done, truncated, info = env.step(3)
            self.assertEqual(done, index == 2999)
            self.assertFalse(truncated)
        self.assertEqual(env.steps, 3000)
        self.assertEqual(env.forced_turns, 15)
        self.assertEqual(set(info['round_scores']), set(range(1,16)))
        self.assertFalse(any(env.action_mask()))

    def test_manual_end_turn_resets_budget_and_does_not_force_twice(self):
        env = NativeTrainingEnv(turn_action_limit=2)
        env.reset(17)
        env.step(3)
        env.step(0)
        self.assertEqual((env.state.round,env.turn_steps,env.forced_turns), (2,0,0))
        env.step(3); env.step(3)
        self.assertEqual((env.state.round,env.turn_steps,env.forced_turns), (3,0,1))

    def test_discovery_at_limit_finishes_choice_before_settlement(self):
        env = NativeTrainingEnv(turn_action_limit=1)
        env.reset(17)
        original = NativeEconomy._apply
        def discover(game, action):
            original(game, action)
            if action.kind == 'freeze':
                game.state.choices = [CardChoice(1, game.state.round, (2,), return_unselected=False)]
        with patch.object(NativeEconomy, '_apply', discover):
            env.step(3)
        self.assertEqual((env.state.round,env.turn_steps), (1,1))
        self.assertTrue(all(a.kind == 'choose' for a in env.legal_actions()))
        env.step(Action('choose',1))
        # A selected card may open a position choice; resolve all remaining
        # modal actions, never cancel or discard them at the budget boundary.
        for _ in range(10):
            if env.state.round == 2: break
            env.step(env.legal_actions()[0])
        self.assertEqual((env.state.round,env.forced_turns), (2,1))
        self.assertFalse(env.state.choices)

    def test_empty_target_cancel_at_limit_completes_then_settles(self):
        env = NativeTrainingEnv(turn_action_limit=1)
        env.reset(17)
        env.state.target = TargetRequest(0, TargetKind.CHANGE_RACE, 'test')
        env.state.target_slots = ()
        env.turn_steps = 1
        env.state.steps = 1
        env.state.trace = [3]
        self.assertEqual(env.legal_actions(), [Action('choice_button')])
        env.step(Action('choice_button'))
        self.assertEqual((env.state.round,env.forced_turns), (2,1))

    def test_failed_automatic_settlement_rolls_back_budget_state_pool_and_rng(self):
        env = NativeTrainingEnv(turn_action_limit=1)
        env.reset(17)
        saved = env.get_state()
        original = NativeEconomy._apply
        def fail(game, action):
            original(game, action)
            if action.kind == 'end_turn':
                game.rng.random()
                raise RuntimeError('injected end effect failure')
        with patch.object(NativeEconomy, '_apply', fail):
            with self.assertRaisesRegex(RuntimeError, 'injected'):
                env.step(3)
        self.assertEqual(env.get_state(), saved)
        env.step(3)
        self.assertEqual((env.state.round,env.forced_turns), (2,1))

    def test_reported_seed_138041_empty_auxiliary_cannot_loop(self):
        env = NativeTrainingEnv()
        env.reset(138041)
        for action in (6,0,2,0,1,1,1,1,20):
            env.step(action)
        self.assertFalse(any(env.state.board))
        self.assertEqual(env.state.shop[9], 160)
        self.assertFalse(env.action_mask()[41])
        before = env.get_state()
        with self.assertRaises(InvalidAction):
            env.step(41)
        self.assertEqual(env.get_state(),before)
        for _ in range(200):
            env.step(3)
        self.assertEqual(env.state.round, 4)

    def test_all_auxiliary_buy_and_play_masks_empty_occupied_and_full_board(self):
        env = NativeTrainingEnv()
        env.reset(17)
        for template in env.rules.templates.values():
            if template.identity != 3: continue
            with self.subTest(template=template.id):
                env.reset(17)
                env.state.shop[1] = env.state.shop[9] = template.id
                env.state.player['gv_玩家的晶体矿数'] = 100
                self.assertNotIn(Action('buy',1), env.legal_actions())
                self.assertNotIn(Action('play',1), env.legal_actions())
                self.assertIn(Action('reserve',1), env.legal_actions())
                self.assertIn(Action('sell_reserve',1), env.legal_actions())
                for slot in range(1,8):
                    from sc2shop.native.state import Card
                    env.state.board[slot] = Card.from_template(env.rules.templates[2],slot)
                    self.assertIn(Action('buy',1), env.legal_actions())
                    self.assertIn(Action('play',1), env.legal_actions())

    def test_snapshot_json_seed_replay_and_queries_do_not_advance_rng(self):
        env = NativeTrainingEnv(turn_action_limit=4, early_tavern_bonuses=None)
        env.reset(17)
        for _ in range(3): env.step(3)
        saved = env.get_state()
        for _ in range(5):
            env.legal_actions(); env.action_mask(); env.observe()
        self.assertEqual(env.get_state(),saved)
        replay = json.loads(json.dumps(env.replay_state(),allow_nan=False))
        other = NativeTrainingEnv(turn_action_limit=4, early_tavern_bonuses=None)
        self.compare_observations(env.observe(),other.restore_replay(replay))
        self.assertEqual(env.get_state(),other.get_state())
        self.assertEqual(env.step(3)[1:], other.step(3)[1:])
        seeded = NativeTrainingEnv(turn_action_limit=4, early_tavern_bonuses=None)
        seeded.reset(17)
        for action in env.state.trace: seeded.step(action)
        self.assertEqual(env.get_state(),seeded.get_state())
        with self.assertRaises(ValueError):
            NativeTrainingEnv(turn_action_limit=5, early_tavern_bonuses=None).restore_replay(replay)
        # Unrecognized data records cannot become executable Python objects.
        with self.assertRaises(ValueError): decode({'record':'Anything','fields':{}})
        before = other.get_state()
        with self.assertRaises(ValueError): other.set_state(replace(before,turn_steps=other.steps+1))
        self.assertEqual(other.get_state(),before)

    def test_imported_overdue_episode_forces_logged_end_turn_preserving_history(self):
        old = NativeEconomy(max_steps=2000)
        old.reset(138041)
        for action in (6,0,2,0,1,1,1,1,20)+(41,)*500:
            old.step(action)
        env = NativeTrainingEnv(early_tavern_bonuses=None)  # unwrapped turn-budget snapshot
        native = replace(old.get_state(),configuration=env._configuration)
        env.set_state(TrainingSnapshot(native,505,0,False))
        self.assertEqual(env.legal_actions(),[Action('end_turn')])
        before = list(env.state.trace)
        obs,_,done,_,info = env.step(0)
        self.assertEqual(env.state.trace,before+[0])
        self.assertEqual(env.state.round,4)
        self.assertTrue(info['forced_end_turn'])
        self.assertFalse(done)
        slot = Slot({'backend':'native','early_tavern_bonuses':None},0,32)
        restored = slot.command('load',dict(replay=env.replay_state(),next_seed=138073))
        self.compare_observations(restored,obs)

    def test_historical_config_and_protocol_do_not_silently_adopt_new_defaults(self):
        historical = dict(DEFAULTS)
        historical.pop('turn_action_limit'); historical.pop('auxiliary_target_mask')
        self.assertEqual(env_config(historical)['turn_action_limit'],0)
        self.assertFalse(env_config(historical)['auxiliary_target_mask'])
        self.assertEqual(env_config(DEFAULTS)['turn_action_limit'],200)

    def test_multiseed_full_horizon_random_legal_paths_restore_at_boundaries(self):
        for seed in (0,1,2,17,113,239,991,1005,19133,19152,138041,138043):
            with self.subTest(seed=seed):
                env = NativeTrainingEnv(turn_action_limit=5)
                env.reset(seed)
                rng = random.Random(seed)
                for index in range(2000):
                    obs,_,done,_,info = env.step(rng.choice(env.legal_actions()))
                    if index % 7 == 0:
                        other = NativeTrainingEnv(turn_action_limit=5)
                        other.restore_replay(json.loads(json.dumps(env.replay_state())))
                        self.assertEqual(env.get_state(),other.get_state())
                    if done: break
                else: self.fail('full 15-round trajectory did not finish')
                self.assertEqual(set(info['round_scores']),set(range(1,16)))


if __name__ == '__main__':
    unittest.main()
