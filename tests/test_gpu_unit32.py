"""Wider learned unit semantics keep Torch/JAX entity routing aligned."""
import unittest
import torch

from sc2shop.gpu.structured_policy import make_policy


class Unit32Test(unittest.TestCase):
    def test_nonempty_board_and_unit_menu_match_jax(self):
        import jax
        import jax.numpy as jnp
        import numpy as np
        from sc2shop.gpu.jax_training import embedding
        from sc2shop.gpu.structured_policy import forward
        torch.manual_seed(50)
        for network in ('entity-rich-unit32-related-value-legacy-3',
                        'entity-rich-unit32-hybrid-fasthead-value-legacy-3'):
            model = make_policy(1069, 20, 256, network, 32)
            self.assertEqual(model.unit.embedding_dim, 32)
            features = torch.zeros(3, 1069)
            features[:, :100] = torch.rand(3, 100)*.1
            features[:, 100:765] = torch.rand(3, 665)*.1
            options = features[:, 765:845].reshape(3, 10, 8)
            options[:, :, 0] = torch.log1p(torch.tensor(2.))/5
            options[:, :, 6:8] = torch.log1p(torch.tensor(3.))/5
            inputs = (features, torch.randint(1, 20, (3, 31)),
                      torch.randint(1, 20, (3, 28)), torch.ones(3, 65, dtype=torch.bool))
            expected, _ = model(*inputs)
            params = {k: jnp.asarray(v.numpy()) for k, v in model.state_dict().items()}
            data = tuple(jnp.asarray(x.numpy()) for x in inputs)
            actual, value = jax.jit(lambda p: forward(p, *data, embedding))(params)
            np.testing.assert_allclose(actual, expected.detach().numpy(), rtol=.02, atol=.001)
            self.assertEqual(value.shape, (3,))
            gradient = jax.jit(jax.grad(lambda p: forward(p, *data, embedding)[0].sum()))(params)
            self.assertTrue(np.count_nonzero(gradient['unit.weight']))


if __name__ == '__main__':
    unittest.main()
