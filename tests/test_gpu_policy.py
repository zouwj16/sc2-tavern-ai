"""Offline encoder/GAE math checks; no environment hot-path checks."""
import unittest
import torch
from sc2shop.gpu.training import advantages


class PolicyMathTest(unittest.TestCase):
    def test_embedding_bag_preserves_padded_mean_and_gradient(self):
        torch.manual_seed(17)
        units=torch.zeros((5,200),dtype=torch.int64)
        for row,count in enumerate((0,1,7,200,200)):
            units[row,:count]=torch.randint(1,12,(count,))
        units[4]=3
        first=torch.randn(12,8,requires_grad=True)
        with torch.no_grad():first[0]=0
        second=first.detach().clone().requires_grad_(True)
        expected=torch.nn.functional.embedding(units,first,padding_idx=0).sum(1)/units.ne(0).sum(1).clamp_min(1)[:,None]
        actual=torch.nn.functional.embedding_bag(units.flatten(),second,torch.arange(0,1000,200),mode='mean',padding_idx=0)
        gradient=torch.randn_like(expected);expected.backward(gradient);actual.backward(gradient)
        torch.testing.assert_close(actual,expected)
        torch.testing.assert_close(first.grad,second.grad)

    def test_terminal_gae_does_not_bootstrap_from_reset_episode(self):
        reward=torch.tensor([[1.],[2.],[3.]])
        done=torch.tensor([[False],[True],[False]])
        value=torch.tensor([[.5],[.6],[.7]])
        result,returns=advantages(reward,done,value,torch.tensor([100.]),gamma=.9,lam=1.)
        torch.testing.assert_close(returns,torch.tensor([[2.8],[2.],[93.]]))
        torch.testing.assert_close(result,returns-value)


if __name__=='__main__':unittest.main()
