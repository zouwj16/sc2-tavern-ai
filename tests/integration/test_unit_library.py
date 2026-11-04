from sc2shop.paths import resolve_data_root
"""Reward libraries are logical initialization, separate from combat metadata."""
import unittest
from sc2shop.host import Host
from sc2shop.rl.environment import TrainingEnv
from sc2shop.galaxy import UnsupportedNative
from pathlib import Path


class UnitLibraryTests(unittest.TestCase):
    def test_morph_catalog_inherits_unit_when_map_overrides_flags(self):
        host = Host(resolve_data_root())
        self.assertEqual(host.call('CatalogFieldValueGet', host.constants['c_gameCatalogAbil'],
                                   'SiegeMode', 'InfoArray[0].Unit', -1), 'SiegeTankSieged')
        self.assertEqual(host.call('AbilityClass', 'SiegeMode'), host.constants['c_classIdCAbilMorph'])
        self.assertGreater(host.call('CatalogFieldValueCount', host.constants['c_gameCatalogUnit'],
                                     'SiegeTank', 'AbilArray', -1), 0)
        with self.assertRaises(UnsupportedNative): host.call('RandomInt', 1, 0)

    def test_reported_shadow_legion_reward_and_unit_pool(self):
        env = TrainingEnv(); obs, _ = env.reset(seed=1096)
        r = env.runtime
        self.assertEqual(r.get('gv_所有卡牌的单位数量'), 243)
        self.assertEqual(r.get('gv_所有卡牌的英雄单位数量'), 50)
        self.assertTrue(all(r.get('gv_所有卡牌的单位类型展示单位')[i] for i in range(1, 244)))
        # Construct the reward directly: the historical shop trajectory changed
        # when the v1.3.5.13 pool gained additional templates.
        r.call('gf_EnterACardToABlankPosition', 1, 114, 1, True)
        r.set('gv_奖励效果_玩家', 1)
        r.set('gv_奖励效果_卡牌索引', 1)
        before = r.host.native_calls['RandomInt']
        card = env._p('gv_cards_of_players')[1]
        units_before = card[r.name('lv_units')]
        r.call('gt_奖励触发器获得随机单位_Func', False, True)
        self.assertGreater(r.host.native_calls['RandomInt'], before)
        self.assertEqual(card[r.name('lv_units')], units_before + 1)
        obs = env.observe()
        done = False
        for _ in range(200):
            if done: break
            legal = [i for i, allowed in enumerate(obs['mask']) if allowed]
            action = 0 if obs['mask'][0] else legal[0]
            obs, _, done, _, _ = env.step(action)
        self.assertTrue(done)
