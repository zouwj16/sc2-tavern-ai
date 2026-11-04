"""Independent critic preserves the distilled policy and its gradients."""
import importlib.util
import unittest

import torch

from sc2shop.gpu.structured_policy import make_policy


class PrivateValueTest(unittest.TestCase):
    def test_policy_unchanged_and_value_gradient_is_private(self):
        torch.manual_seed(19)
        old = make_policy(1069, 20, 256, 'entity-rich-legacy-3', 32)
        new = make_policy(1069, 20, 256, 'entity-rich-value-legacy-3', 32)
        new.load_state_dict({k: v for k, v in old.state_dict().items()
                             if not k.startswith('critic.')}, strict=False)
        features = torch.zeros(4, 1069)
        features[:, :100] = torch.rand(4, 100)*.1
        inputs = (features, torch.zeros(4, 31, dtype=torch.long),
                  torch.zeros(4, 28, dtype=torch.long), torch.ones(4, 65, dtype=torch.bool))
        old_logits, _ = old(*inputs)
        logits, value = new(*inputs)
        torch.testing.assert_close(logits, old_logits, rtol=0, atol=0)
        value.square().sum().backward()
        self.assertTrue(any(p.grad is not None and torch.count_nonzero(p.grad)
                            for name, p in new.named_parameters() if name.startswith('critic.')))
        self.assertTrue(all(p.grad is None or not torch.count_nonzero(p.grad)
                            for name, p in new.named_parameters() if not name.startswith('critic.')))
        if importlib.util.find_spec('jax'):
            import jax
            import jax.numpy as jnp
            import numpy as np
            from sc2shop.gpu.jax_training import embedding
            from sc2shop.gpu.structured_policy import forward
            data = tuple(jnp.asarray(x.numpy()) for x in inputs)
            old_params = {k: jnp.asarray(v.numpy()) for k, v in old.state_dict().items()}
            params = {k: jnp.asarray(v.numpy()) for k, v in new.state_dict().items()}
            predict = jax.jit(lambda p: forward(p, *data, embedding))
            np.testing.assert_allclose(predict(params)[0], predict(old_params)[0], rtol=1e-6, atol=1e-6)
            gradient = jax.jit(jax.grad(lambda p: forward(p, *data, embedding)[1].sum()))(params)
            self.assertTrue(any(np.count_nonzero(v) for k, v in gradient.items() if k.startswith('critic.')))
            self.assertTrue(all(not np.count_nonzero(v) for k, v in gradient.items() if not k.startswith('critic.')))


if __name__ == '__main__':
    unittest.main()
