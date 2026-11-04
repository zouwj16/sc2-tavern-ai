"""Covert Ops grants its unit but never repeats a completed task reward."""
import unittest
from unittest.mock import patch

from sc2shop.native.environment import NativeEconomy
from sc2shop.native.auxiliary import deploy
from sc2shop.native.events import EventKind


class CovertOpsCompletionTests(unittest.TestCase):
    def env(self, template=3):
        env = NativeEconomy()
        env.reset(17)
        env._enter_card(template, 1)
        env.state.choices.clear()
        env.state.player['gv_玩家的酒馆等级'] = 5
        return env

    def test_completed_treasure_keeps_rng_pool_and_choices_but_grants_spectre(self):
        for progress in (5, 6, 20):
            with self.subTest(progress=progress):
                env = self.env()
                card = env.state.board[1]
                card.custom[8] = progress
                rng = env.rng.getstate()
                pool = list(env.pool.remaining)
                units = sum(u.type == 'Spectre' for u in card.units)
                with patch.object(env.events, 'emit', wraps=env.events.emit) as emit:
                    deploy(env, 159, 1)
                self.assertEqual(card.custom[8], progress)
                self.assertEqual(sum(u.type == 'Spectre' for u in card.units), units + 1)
                self.assertFalse(env.state.choices)
                self.assertEqual(env.rng.getstate(), rng)
                self.assertEqual(env.pool.remaining, pool)
                self.assertFalse(any(c.args[0].kind in (EventKind.MISSION_SELF, EventKind.MISSION_ANY, EventKind.MISSION_AFTER) for c in emit.call_args_list))

    def test_unfinished_treasure_discovers_current_tier_only_once(self):
        for progress in (0, 4):
            with self.subTest(progress=progress):
                env = self.env()
                env.state.board[1].custom[8] = progress
                deploy(env, 159, 1)
                self.assertEqual(env.state.board[1].custom[8], 5)
                self.assertEqual(len(env.state.choices), 1)
                choice = env.state.choices[0]
                self.assertTrue(choice.options)
                for option in choice.options:
                    self.assertEqual(env.rules.templates[option.value].tier, 5)
                rng = env.rng.getstate()
                deploy(env, 159, 1)
                self.assertEqual(len(env.state.choices), 1)
                self.assertEqual(env.rng.getstate(), rng)

    def test_every_task_guard_and_gold_repeat(self):
        for template, index, threshold in ((1,7,2),(3,8,5),(9,9,2),(10,10,3),(21,12,6),(94,14,4)):
            for completed in (False, True):
                with self.subTest(template=template, completed=completed):
                    env = self.env(template)
                    card = env.state.board[1]
                    card.custom[index] = threshold if completed else threshold - 1
                    card.gold = True
                    with patch.object(env.events, 'emit') as emit:
                        deploy(env, 159, 1)
                    kinds = [c.args[0].kind for c in emit.call_args_list if c.args[0].kind in (EventKind.MISSION_SELF, EventKind.MISSION_ANY, EventKind.MISSION_AFTER)]
                    repeat = 2 if index == 12 and card.identity != 8 else 1
                    expected = [] if completed else [EventKind.MISSION_SELF, EventKind.MISSION_ANY] * repeat + [EventKind.MISSION_AFTER] * repeat
                    self.assertEqual(kinds, expected)
                    self.assertEqual(card.custom[index], threshold)

    def test_non_task_target_still_receives_spectre(self):
        env = self.env(2)
        card = env.state.board[1]
        units = sum(u.type == 'Spectre' for u in card.units)
        deploy(env, 159, 1)
        self.assertEqual(sum(u.type == 'Spectre' for u in card.units), units + 1)
        self.assertFalse(env.state.choices)

    def test_fused_outlaw_has_no_active_mission_and_keeps_all_counters(self):
        from sc2shop.rl.native_environment import NativeTrainingEnv
        from sc2shop.native.fusion import combine
        env=NativeTrainingEnv(hero='泰凯斯',freeze_end_turn=False)
        env.reset(17)
        env._enter_card(60,2)
        combine(env,2,1)
        card=env.state.board[1]
        self.assertEqual((card.behavior,card.identity,card.custom5),('outlaw',8,0))
        counters=list(card.custom);rng=env.rng.getstate()
        units=sum(u.type=='Spectre' for u in card.units)
        with patch.object(env.events,'emit',wraps=env.events.emit) as emit:deploy(env,159,1)
        self.assertEqual(card.custom,counters)
        self.assertEqual(card.custom5,0)
        self.assertEqual(sum(u.type=='Spectre' for u in card.units),units+1)
        self.assertEqual(env.rng.getstate(),rng)
        self.assertFalse(any(c.args[0].kind in (EventKind.MISSION_SELF,EventKind.MISSION_ANY,EventKind.MISSION_AFTER) for c in emit.call_args_list))
