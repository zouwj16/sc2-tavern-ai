import unittest
import torch
from sc2shop.gpu.monte_carlo_warmup import completed_returns


class CompletedReturnsTest(unittest.TestCase):
    def test_complete_episodes_exclude_padding_and_truncation(self):
        rewards=torch.tensor([[1.,10.,4.],[2.,20.,5.],[0.,30.,6.]])
        dones=torch.tensor([[False,False,False],[True,False,False],[True,True,False]])
        targets,valid=completed_returns(rewards,dones)
        torch.testing.assert_close(targets,torch.tensor([[3.,60.,15.],[2.,50.,11.],[0.,30.,6.]]))
        self.assertEqual(valid.tolist(),[[True,True,False],[True,True,False],[False,True,False]])
