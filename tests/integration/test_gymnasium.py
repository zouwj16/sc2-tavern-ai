import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec('gymnasium'),'Optional Gymnasium not installed')
class GymTests(unittest.TestCase):
    def test_encoder_space_mask_and_step(self):
        import numpy as np
        import gymnasium as gym
        from sc2shop.gymnasium_env import GymShopEnv
        # Minimal encoder for adapter testing, not a sufficient learning state.
        def encode(obs):return np.asarray([obs['round'],obs['minerals'],obs['gas']],dtype=np.float32)
        env=GymShopEnv(encode,gym.spaces.Box(0,100,(3,),dtype=np.float32),max_rounds=1)
        obs,info=env.reset(seed=7)
        self.assertTrue(env.observation_space.contains(obs))
        self.assertEqual(len(info['action_mask']),env.action_space.n)
        self.assertTrue(np.array_equal(info['action_mask'],env.action_masks()))
        # Action zero is end_turn; numpy integer actions work in the wrapper.
        obs,reward,term,trunc,info=env.step(np.int64(0))
        self.assertTrue(env.observation_space.contains(obs))
        self.assertEqual((reward,term,trunc),(0,False,True))
        self.assertFalse(env.action_masks().any())
