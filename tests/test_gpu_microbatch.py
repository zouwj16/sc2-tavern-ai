"""Microbatch accumulation preserves minibatch Adam semantics."""
import importlib.util
import unittest
import numpy as np


@unittest.skipUnless(importlib.util.find_spec('jax'),'optional JAX backend not installed')
class MicrobatchTest(unittest.TestCase):
    def test_accumulation_before_clipping_and_adam(self):
        import torch
        import jax
        import jax.numpy as jnp
        from sc2shop.gpu.jax_training import Learner
        torch.manual_seed(17)
        model=torch.nn.Linear(2,1)
        def loss(params,data,index,*args):
            x=data[0][index]
            prediction=x@params['weight'].T+params['bias']
            return jnp.square(prediction-x[:,:1]*.3).mean()
        whole=Learner(model,lr=3e-4,loss_function=loss)
        split=Learner(model,lr=3e-4,loss_function=loss,microbatch=4)
        data=(jnp.arange(64,dtype=jnp.float32).reshape(32,2)/30,)
        indices=jnp.arange(32).reshape(2,16)
        whole.learn(data,indices);split.learn(data,indices)
        self.assertEqual(int(split.step),2)
        for name in ('params','m','v'):
            for actual,expected in zip(jax.tree.leaves(getattr(split,name)),jax.tree.leaves(getattr(whole,name))):
                np.testing.assert_allclose(actual,expected,rtol=2e-6,atol=2e-7)


if __name__=='__main__':unittest.main()
