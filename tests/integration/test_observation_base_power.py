import copy
import unittest
from unittest.mock import patch

import numpy as np

from sc2shop.native.heroes import NAMES, IDS
from sc2shop.native.state import Unit, ChoiceOption
from sc2shop.rl.native_environment import NativeTrainingEnv


class BasePowerObservationTests(unittest.TestCase):
    def env(self, hero='雷诺'):
        env = NativeTrainingEnv(observation_encoding='structured-v2', hero=hero)
        env.reset(17)
        env.state.choices.clear()
        env.state.board = [None]*8
        env._enter_card(2, 1)
        env.state.choices.clear()
        env.state.board[1].units = [Unit('Marine'), Unit('Zealot'), Unit('Immortal'), Unit('Zealot', True)]
        return env

    def assert_power(self, env, obs):
        field = env.schema['card_features'].index('power')
        total = 0
        for slot in range(1, 8):
            card = env.state.board[slot]
            expected = sum(env.rules.reward_unit_values[u.type] for u in card.units if u.type and not u.phantom) if card else 0
            self.assertAlmostEqual(np.expm1(obs['cards'][13+slot, field]), expected, delta=max(.02, expected*1e-6))
            total += expected
        self.assertAlmostEqual(np.expm1(obs['global'][2])*env.scale, total, delta=max(.02, total*1e-6))

    def test_all_heroes_ignore_bonuses_preserve_information_and_state(self):
        for hero in NAMES:
            with self.subTest(hero=hero):
                env = self.env(hero)
                card = env.state.board[1]
                plain = env.observe()
                card.upgrades = [4, 10, 19, 27, 28, 29, 31, 32, 34]
                env.state.hero_state['forge_points'] = 40
                env.state.positions['gv_献祭卡牌额外资源'][1] = 9999
                env.state.positions['gv_献祭生命值'][1] = 6000
                state, rng, pool = copy.deepcopy(env.state), env.rng.getstate(), env.pool.snapshot()
                with patch.object(env, 'card_power', side_effect=AssertionError('scoring used')), patch.object(env, 'power', side_effect=AssertionError('scoring used')):
                    obs = env.observe()
                self.assert_power(env, obs)
                self.assertEqual(obs['heroes'][0], IDS[hero])
                self.assertFalse(np.array_equal(plain['sequences'][14], obs['sequences'][14]))
                self.assertEqual(env.state, state)
                self.assertEqual(env.rng.getstate(), rng)
                self.assertEqual(env.pool.snapshot(), pool)

    def test_full_board_sum_empty_slots_and_unit_changes(self):
        env = self.env()
        env._enter_card(2, 5)
        env.state.choices.clear()
        env.state.board[5].units = [Unit('Zergling')]*11
        self.assert_power(env, env.observe())
        env.state.board[1].units.append(Unit('Marine'))
        self.assert_power(env, env.observe())
        env.state.board = [None]*8
        self.assert_power(env, env.observe())

    def test_shop_reserve_discovery_and_upgrade_menu(self):
        env = self.env()
        env.state.shop[1] = env.state.shop[9] = 2
        choice = env._new_choice('', linked=1)
        choice.options = (ChoiceOption(1, 2), ChoiceOption(4, 27, affected=env.state.board[1].instance_id))
        with patch.object(env, '_choose_card', side_effect=AssertionError('preview executed')):
            obs = env.observe()
        fields = env.schema['card_features']
        self.assertEqual(len(fields), 88)
        self.assertFalse(any('gain' in f for f in fields))
        self.assertEqual(env.schema['version'], 13)
        template = env.encoder.templates[2]
        expected = sum(env.rules.reward_unit_values[u.type] for u in template.units if u.type and not u.phantom)
        for index in (0, 8, 21):
            self.assertAlmostEqual(np.expm1(obs['cards'][index, fields.index('power')]), expected, delta=.02)
        self.assertTrue(obs['present'][22])
        self.assertGreater(len(obs['sequences'][22]), 0)


if __name__ == '__main__':
    unittest.main()
