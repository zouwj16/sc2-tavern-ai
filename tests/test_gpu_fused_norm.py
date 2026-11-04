"""GPU-only numerical checks for the fused entity normalization kernel."""
import unittest
import os
import numpy as np


@unittest.skipUnless(os.environ.get('SC2_RUN_GPU_TESTS')=='1','explicit GPU kernel test')
class FusedNormTest(unittest.TestCase):
    def test_forward_and_all_three_gradients(self):
        import torch  # Load CUDA libraries before JAX.
        import jax
        import jax.numpy as jnp
        from sc2shop.gpu.fused_norm import layer_norm
        def reference(x,w,b):
            centered=x-x.mean(-1,keepdims=True)
            return centered*jax.lax.rsqrt((centered*centered).mean(-1,keepdims=True)+1e-5)*w+b
        for shape in ((19,32,128),(2,128),(17,64)):
            rng=np.random.default_rng(17)
            x=jnp.asarray(rng.normal(size=shape),dtype=jnp.float32)
            w=jnp.asarray(rng.normal(size=shape[-1]),dtype=jnp.float32)
            b=jnp.asarray(rng.normal(size=shape[-1]),dtype=jnp.float32)
            dy=jnp.asarray(rng.normal(size=shape),dtype=jnp.float32)
            np.testing.assert_allclose(jax.jit(layer_norm)(x,w,b),jax.jit(reference)(x,w,b),rtol=2e-5,atol=2e-5)
            def derivative(fn):
                return jax.jit(jax.grad(lambda x,w,b:(fn(x,w,b)*dy).sum(),argnums=(0,1,2)))(x,w,b)
            for actual,expected in zip(derivative(layer_norm),derivative(reference)):
                np.testing.assert_allclose(actual,expected,rtol=3e-5,atol=5e-5)


if __name__=='__main__':unittest.main()
