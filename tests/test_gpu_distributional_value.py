"""GPU/JAX parity and value-only warmup tests for 51-bin symlog distributional critic."""
import importlib.util
import unittest

import torch

from sc2shop.gpu.structured_policy import DIST_VALUE_BINS, make_policy, two_hot_probs
from sc2shop.gpu.student_expansion import expand


class DistributionalValueJaxTest(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('jax'), 'JAX not installed')
    def test_jax_parity_value_only_warmup_and_ppo_step(self):
        import jax
        import jax.numpy as jnp
        import numpy as np
        from sc2shop.gpu.jax_training import Learner, distributional_value_loss, embedding
        from sc2shop.gpu.structured_policy import forward as structured_forward

        torch.manual_seed(31)
        kind = 'gpu-entity-heromem-rewardids-roleids-rich-countdense-menuvocab-legacy-3'
        arch = dict(kind=kind, features=1378, width=256, token_width=128, hero_count=64, ffn_width=256)
        base = make_policy(1378, 244, 256, kind[4:], 128, 64, ffn_width=256, policy_units=244)
        expanded, _ = expand(dict(model=base.state_dict(), architecture=arch), distributional_value=True)
        model = make_policy(1378, 244, 256, expanded['architecture']['kind'][4:], 128, 64, ffn_width=256, policy_units=244)
        model.load_state_dict(expanded['model'], strict=True)
        # Non-zero final layer to exercise full distribution parity
        with torch.no_grad():
            model.critic.net[3].weight.normal_(0, 0.1)
            model.critic.net[3].bias.normal_(0, 0.1)

        batch = 8
        features = torch.rand(batch, 1378) * 0.1
        features[:, 1] = torch.log1p(torch.tensor([1., 5., 12., 20., 33., 44., 55., 63.])) / 5.
        features[:, 1074:1154] = 0.
        templates = torch.zeros(batch, 1019, dtype=torch.long)
        templates[:, :59] = torch.randint(1, 301, (batch, 59))
        templates[:, 459:1004] = torch.randint(0, 3, (batch, 545))
        units = torch.randint(0, 3, (batch, 7 * 244 + 20))
        mask = torch.ones(batch, 65, dtype=torch.bool)
        returns = torch.tensor([-4.2, 0.0, 3.5, 8.2, 12.7, 16.4, 24.5, 42.0])

        with torch.no_grad():
            pt_logits, pt_val, pt_vlogits = model(features, templates, units, mask, return_value_logits=True)
            pt_loss = -(two_hot_probs(returns, model.critic.bins) * pt_vlogits.log_softmax(-1)).sum(-1).mean()

        params = {k: jnp.asarray(v.detach().numpy()) for k, v in model.state_dict().items()}
        j_inputs = tuple(jnp.asarray(x.numpy()) for x in (features, templates, units, mask))
        j_logits, j_val, j_vlogits = jax.jit(
            lambda p: structured_forward(p, *j_inputs, embedding, return_value_logits=True)
        )(params)
        j_loss = distributional_value_loss(j_vlogits, jnp.asarray(returns.numpy()), params['critic.bins'])

        np.testing.assert_allclose(np.asarray(j_logits), pt_logits.numpy(), rtol=3e-2, atol=5e-2)
        np.testing.assert_allclose(np.asarray(j_vlogits), pt_vlogits.numpy(), rtol=3e-2, atol=5e-2)
        np.testing.assert_allclose(np.asarray(j_val), pt_val.numpy(), rtol=3e-2, atol=1e-1)
        np.testing.assert_allclose(float(j_loss), float(pt_loss), rtol=2e-2, atol=2e-2)

        # Value-only warmup must freeze all non-critic params and critic.bins, while reducing loss.
        if torch.cuda.is_available():
            model = model.cuda()
        learner = Learner(model, lr=1e-4, microbatch=4)
        before_params = {k: np.array(jax.device_get(v), copy=True) for k, v in learner.params.items()}
        device = learner.hyper.device
        j_dev_inputs = tuple(jax.device_put(x, device) for x in j_inputs)
        actions = jax.device_put(jnp.zeros(batch, dtype=jnp.int32), device)
        old_lp = jax.device_put(jnp.zeros(batch, dtype=jnp.float32), device)
        adv = jax.device_put(jnp.ones(batch, dtype=jnp.float32), device)
        j_returns = jax.device_put(jnp.asarray(returns.numpy()), device)
        data = (*j_dev_inputs, actions, old_lp, adv, j_returns)
        indices = jax.device_put(jnp.arange(batch, dtype=jnp.int32)[None, :], device)
        loss0 = float(learner.learn(data, indices, value_only=True))
        for _ in range(15):
            loss_n = float(learner.learn(data, indices, value_only=True))
        self.assertLess(loss_n, loss0)
        for k, v in learner.params.items():
            if not k.startswith('critic.') or k == 'critic.bins':
                np.testing.assert_array_equal(np.asarray(jax.device_get(v)), before_params[k], err_msg=f'{k} mutated during value_only')
        self.assertTrue(any(not np.array_equal(np.asarray(jax.device_get(learner.params[k])), before_params[k])
                            for k in learner.params if k.startswith('critic.net.')))

        # Full PPO step updates both policy and critic.net.*, still keeps critic.bins bit-exact.
        before_ppo = {k: np.array(jax.device_get(v), copy=True) for k, v in learner.params.items()}
        learner.learn(data, indices, value_only=False)
        np.testing.assert_array_equal(np.asarray(jax.device_get(learner.params['critic.bins'])), before_ppo['critic.bins'])
        self.assertTrue(any(not np.array_equal(np.asarray(jax.device_get(learner.params[k])), before_ppo[k])
                            for k in learner.params if not k.startswith('critic.')))


if __name__ == '__main__':
    unittest.main()
