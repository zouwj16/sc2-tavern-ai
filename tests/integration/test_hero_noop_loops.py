"""Cost-free hero decisions must resolve, consume a use, or consume real units."""
import json
import unittest
from dataclasses import replace

import numpy as np

from sc2shop.native import heroes_fourth as fourth
from sc2shop.native.state import Action, InvalidAction, Unit
from sc2shop.rl.native_environment import NativeTrainingEnv
from sc2shop.rl.native_snapshot import decode, encode


class HeroNoopLoopTests(unittest.TestCase):
    def env(self, hero):
        # These checks must pass without the emergency action budget.
        env = NativeTrainingEnv(hero=hero, turn_action_limit=0)
        env.reset(17)
        return env

    def card(self, env, slot, units):
        env._enter_card(2, slot)
        card = env.state.board[slot]
        card.units = units
        return card

    def test_starport_each_mode_blocks_same_choice_and_repeated_activation(self):
        for mode in range(4):
            with self.subTest(mode=mode):
                env = self.env('星港')
                env.state.hero_state['starport_mode'] = mode
                env.step(Action('hero_skill'))
                self.assertEqual([o.value for o in env.state.choices[0].rows], list(range(4)))
                expected = [Action('choose', i + 1) for i in range(4) if i != mode]
                self.assertEqual(env.legal_actions(), expected)
                with self.assertRaises(InvalidAction):
                    env.step(Action('choose', mode + 1))
                env.step(expected[-1])
                self.assertEqual(env.state.hero_state['used'], 1)
                before = encode(env.get_state())
                for _ in range(99):
                    with self.assertRaises(InvalidAction):
                        env.step(Action('hero_skill'))
                self.assertEqual(encode(env.get_state()), before)
                self.assertEqual(env.forced_turns, 0)

    def test_starport_commit_survives_restore_then_resets_after_conversion(self):
        env = self.env('星港')
        self.card(env, 1, [Unit('Marine')])
        env.state.player['gv_玩家的酒馆等级'] = 2
        env.step(Action('hero_skill'))
        env.step(Action('choose', 2))  # Viking, with stable menu/action numbering.
        observation = env.observe()
        snapshot = json.loads(json.dumps(encode(env.get_state())))
        clone = self.env('星港')
        clone.set_state(decode(snapshot))
        np.testing.assert_array_equal(clone.observe()['mask'], observation['mask'])
        np.testing.assert_array_equal(clone.observe()['hero_features'], observation['hero_features'])
        self.assertNotIn(Action('hero_skill'), clone.legal_actions())
        clone.step(Action('end_turn'))
        self.assertEqual(clone.state.board[1].units[0].type, 'VikingFighter')
        self.assertIn(Action('hero_skill'), clone.legal_actions())
        clone.step(Action('hero_skill'))
        self.assertNotIn(Action('choose', 2), clone.legal_actions())

    def test_starport_old_pending_menu_cannot_reselect_current_mode(self):
        env = self.env('星港')
        env.step(Action('hero_skill'))
        choice = env.state.choices[0]
        choice.options = tuple(replace(o, accepts_mouse=True) for o in choice.options)
        snapshot = json.loads(json.dumps(encode(env.get_state())))
        env.set_state(decode(snapshot))
        self.assertNotIn(Action('choose', 1), env.legal_actions())
        env.step(Action('choose', 4))
        self.assertNotIn(Action('hero_skill'), env.legal_actions())

    def test_starport_final_round_has_no_future_conversion_to_configure(self):
        env = self.env('星港')
        for _ in range(14):
            env.step(Action('end_turn'))
        self.assertEqual(env.state.round, 15)
        self.assertIn(Action('hero_skill'), env.legal_actions())
        env.step(Action('end_turn'))
        self.assertEqual(env.state.round, 16)
        self.assertNotIn(Action('hero_skill'), env.legal_actions())
        self.assertIn(Action('end_turn'), env.legal_actions())

    def test_swann_rejects_empty_biological_special_phantom_and_factory(self):
        cases = [[], [Unit('Marine')], [Unit('Part')], [Unit('TechLab')],
                 [Unit('SiegeTank', True)]]
        for units in cases:
            with self.subTest(units=units):
                env = self.env('斯旺')
                self.card(env, 1, units)
                self.assertEqual(fourth.targets(env), [])
                self.assertNotIn(Action('hero_skill'), env.legal_actions())
                with self.assertRaises(InvalidAction):
                    env.step(Action('hero_skill'))
        env = self.env('斯旺')
        fourth.factory_part(env)
        env.state.board[1].units.append(Unit('SiegeTank'))
        self.assertEqual(fourth.targets(env), [])

    def test_swann_depletion_removes_target_but_new_real_units_reenable_it(self):
        env = self.env('斯旺')
        self.card(env, 1, [Unit('Marine')])
        card = self.card(env, 2, [Unit('SiegeTank'), Unit('SiegeTank', True)])
        env.step(Action('hero_skill'))
        self.assertEqual(env.legal_actions(), [Action('position', 2)])
        with self.assertRaises(InvalidAction):
            env.step(Action('position', 1))
        env.step(Action('position', 2))
        self.assertEqual(card.units, [Unit('SiegeTank', True)])
        factory = next(c for c in env.state.board if c and c.behavior == 'factory')
        self.assertEqual(sum(u.type == 'Part' for u in factory.units), 1)
        self.assertNotIn(Action('hero_skill'), env.legal_actions())
        snapshot = json.loads(json.dumps(encode(env.get_state())))
        env.set_state(decode(snapshot))
        self.assertNotIn(Action('hero_skill'), env.legal_actions())
        env.state.board[2].units.append(Unit('SiegeTank'))
        self.assertIn(Action('hero_skill'), env.legal_actions())
        env.step(Action('hero_skill'))
        env.step(Action('position', 2))
        self.assertNotIn(Action('hero_skill'), env.legal_actions())
        self.assertEqual(env.forced_turns, 0)

    def test_colossus_pending_kerrigan_keeps_one_resolution_when_board_fills(self):
        env = self.env('巨像')
        # Full reserve sends the skill's rewards directly to the board. The
        # first reward opens a selector; the next ordinary card fills its gap.
        for i in range(1, 9):
            env._clear_good(i, return_to_pool=True)
        for i in range(9, 15):
            env._set_good(i, 6)
        for i in range(1, 7):
            self.card(env, i, [Unit('Marine')])
        env.state.board[6].template_id = 76
        env._set_good(1, 76)
        env._set_good(2, 6)
        env.state.player['gv_玩家的晶体矿数'] = 15
        env.step(Action('hero_skill'))
        self.assertTrue(all(env.state.board[1:]))
        self.assertEqual(env.state.selection.template, 76)
        self.assertEqual(env.legal_actions(), [Action('position', 1)])
        snapshot = json.loads(json.dumps(encode(env.get_state())))
        env.set_state(decode(snapshot))
        self.assertEqual(env.legal_actions(), [Action('position', 1)])
        before_units = [[(u.type, u.phantom) for u in c.units] for c in env.state.board[1:]]
        before_ids = [c.instance_id for c in env.state.board[1:]]
        before_pool = env.pool.snapshot()
        env.step(Action('position', 1))
        self.assertIsNone(env.state.selection)
        self.assertEqual(before_ids, [c.instance_id for c in env.state.board[1:]])
        self.assertEqual(before_units, [[(u.type, u.phantom) for u in c.units] for c in env.state.board[1:]])
        self.assertEqual(before_pool, env.pool.snapshot())
        self.assertTrue(env.legal_actions())
        self.assertEqual(env.forced_turns, 0)


if __name__ == '__main__':
    unittest.main()
