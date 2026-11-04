"""War Mobilization's custom-card boundary, independent of old invalid replays."""
import unittest
from sc2shop.rl.environment import TrainingEnv


class WarMobilizationTests(unittest.TestCase):
    def test_reward_with_negative_template_and_normal_tier_unchanged(self):
        env = TrainingEnv()
        env.reset(22)
        r = env.runtime
        # The former training replay included unrestricted swap actions, which
        # were never legal for a no-hero player. Build the boundary explicitly.
        r.call('gf_EnterACardToABlankPosition', 1, 1, 1, True)
        r.call('gf_EnterACardToABlankPosition', 1, 23, 2, True)
        r.call('gf_EnterACardToABlankPosition', 1, 23, 3, True)
        cards = r.get('gv_cards_of_players')[1]
        cards[2][r.name('lv_index')] = -1
        cards[2][r.name('lv_star')] = 6
        custom = [i for i in range(1,8) if cards[i][r.name('lv_index')] < 0]
        self.assertTrue(custom)
        # v1.3.5.13 reads the live card tier in the original reward callback;
        # the simulator no longer needs its former template-index shim.
        self.assertNotIn('sim_WarMobilizationTier', r.program.functions)
        # Exercise the real reward callback and its tier exclusion loop.
        r.set('gv_选择对话框触发玩家', 1)
        r.set('gv_选择对话框触发关联值', 1)
        r.set('gv_选择对话框触发选项值', 2)
        r.set('gv_选择对话框触发选项值字符串', 'dd')
        r.call('gt_响应奖励触发器_战争动员_Func', False, True)
        from sc2shop import Action
        self.assertNotIn(Action('position', 1), env.legal_actions())
        self.assertIn(Action('position', 3), env.legal_actions())
        self.assertNotIn(Action('position', 2), env.legal_actions())
        env._setp('gv_玩家的瓦斯数', 2)
        observation, _, done, _, _ = env.step(env.actions.index(Action('position', 3)))
        self.assertFalse(done)
        self.assertTrue(observation['mask'].any())


if __name__ == '__main__': unittest.main()
