"""Compare short attention to the independent actor expression on real GPU."""
import os
import unittest
import numpy as np


@unittest.skipUnless(os.environ.get('SC2_RUN_GPU_TESTS') == '1', 'explicit GPU kernel test')
class FusedAttentionTest(unittest.TestCase):
    def test_forward_and_qkv_gradients(self):
        import torch
        import jax
        import jax.numpy as jnp
        from sc2shop.gpu.fused_attention import attention, reference
        rng = np.random.default_rng(20261031)
        for batch, scale in ((1, .1), (17, 1.), (64, 3.), (3, 0.)):
            qkv = jnp.asarray(rng.normal(size=(batch, 32, 384)) * scale, jnp.bfloat16)
            present = jnp.asarray(rng.random((batch, 32)) > .6).at[:, 0].set(True)
            # Include only-context and fully masked rows. The latter is absent
            # in entity worlds, but must retain the expression's zero Q/K VJP.
            if batch > 1:
                present = present.at[0].set(False).at[1].set(False).at[1, 0].set(True)
            dy = jnp.asarray(rng.normal(size=(batch, 32, 128)), jnp.bfloat16)
            actual, expected = jax.jit(attention)(qkv, present), jax.jit(reference)(qkv, present)
            np.testing.assert_allclose(np.asarray(actual, np.float32), np.asarray(expected, np.float32), rtol=.02, atol=.02)
            def derivative(fn):
                return jax.jit(jax.grad(lambda x:(fn(x, present).astype(jnp.float32) * dy).sum()))(qkv)
            actual, expected = derivative(attention), derivative(reference)
            actual, expected = np.asarray(actual, np.float32), np.asarray(expected, np.float32)
            relative = np.linalg.norm(actual - expected) / max(np.linalg.norm(expected), 1e-8)
            self.assertLess(relative, .01)
            bias = jnp.asarray(rng.normal(size=(384,)) * .5, jnp.float32)
            actual_b = jax.jit(lambda x, b: attention(x, present, b))(qkv, bias)
            expected_b = jax.jit(lambda x, b: reference(x + b.astype(x.dtype), present))(qkv, bias)
            np.testing.assert_allclose(np.asarray(actual_b, np.float32), np.asarray(expected_b, np.float32), rtol=.02, atol=.02)
            gb_actual = jax.jit(jax.grad(lambda x, b: (attention(x, present, b).astype(jnp.float32) * dy).sum(), argnums=(0, 1)))(qkv, bias)
            gb_expected = jax.jit(jax.grad(lambda x, b: (reference(x + b.astype(x.dtype), present).astype(jnp.float32) * dy).sum(), argnums=(0, 1)))(qkv, bias)
            for a, e in zip(gb_actual, gb_expected):
                af, ef = np.asarray(a, np.float32), np.asarray(e, np.float32)
                self.assertLess(np.linalg.norm(af - ef) / max(np.linalg.norm(ef), 1e-8), .01)


if __name__ == '__main__':
    unittest.main()
