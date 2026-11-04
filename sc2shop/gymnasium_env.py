"""Optional Gymnasium adapter with an explicit application-supplied encoder.

The source observation is nested, variable-sized game state. Choosing how to
encode unit types/effects for a network is part of the training model, so this
adapter deliberately requires an encoder and its declared Gymnasium space.
"""
import gymnasium as gym
import numpy as np
from .env import ShopEnv


class GymShopEnv(gym.Env):
    metadata={'render_modes':[]}

    def __init__(self,encoder,observation_space,**shop_options):
        super().__init__()
        self.shop=ShopEnv(**shop_options)
        self.encoder=encoder
        self.observation_space=observation_space
        self.action_space=gym.spaces.Discrete(len(self.shop.actions))

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        episode_seed=int(self.np_random.integers(0,2**32)) if seed is None else seed
        obs,info=self.shop.reset(seed=episode_seed,options=options)
        info['action_mask']=np.asarray(obs['action_mask'],dtype=np.bool_)
        return self.encoder(obs),info

    def step(self,action):
        obs,reward,terminated,truncated,info=self.shop.step(int(action))
        info['action_mask']=np.asarray(obs['action_mask'],dtype=np.bool_)
        return self.encoder(obs),reward,terminated,truncated,info

    def action_masks(self):
        return np.asarray(self.shop.action_mask(),dtype=np.bool_)
