"""GPU/JAX tests for Learner.exit_learn: KL reduction, critic freeze, and KL trust gate."""
import importlib.util
import unittest

import torch

from sc2shop.gpu.structured_policy import make_policy


class OnlineExitJaxTest(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('jax'), 'JAX not installed')
    def test_exit_learn_reduces_kl_freezes_critic_and_enforces_kl_gate(self):
        import jax
        import jax.numpy as jnp
        import numpy as np
        from sc2shop.gpu.jax_training import Learner

        torch.manual_seed(41)
        kind = 'entity-heromem-rewardids-roleids-rich-countdense-menuvocab-legacy-3'
        model = make_policy(1378, 244, 256, kind, 128, 64, ffn_width=256, policy_units=244)
        if torch.cuda.is_available():
            model = model.cuda()
        learner = Learner(model, lr=1e-4, microbatch=4)
        device = learner.hyper.device

        batch = 8
        features = torch.rand(batch, 1378) * 0.1
        features[:, 1] = torch.log1p(torch.tensor([1., 5., 12., 20., 33., 44., 55., 63.])) / 5.
        features[:, 1074:1154] = 0.
        templates = torch.zeros(batch, 1019, dtype=torch.long)
        templates[:, :59] = torch.randint(1, 301, (batch, 59))
        templates[:, 459:1004] = torch.randint(0, 3, (batch, 545))
        units = torch.randint(0, 3, (batch, 7 * 244 + 20))
        mask = torch.zeros(batch, 65, dtype=torch.bool)
        mask[:, :8] = True
        targets = torch.zeros(batch, 65, dtype=torch.float32)
        targets[:, 2] = 0.7
        targets[:, 5] = 0.3

        data = tuple(jax.device_put(jnp.asarray(x.numpy()), device)
                     for x in (features, templates, units, mask, targets))
        indices = jax.device_put(jnp.stack([jnp.arange(batch, dtype=jnp.int32)] * 4), device)

        before_params = {k: np.array(jax.device_get(v), copy=True) for k, v in learner.params.items()}
        before_m = {k: np.array(jax.device_get(v), copy=True) for k, v in learner.m.items()}
        before_v = {k: np.array(jax.device_get(v), copy=True) for k, v in learner.v.items()}

        # Tight KL gate rejects all updates and keeps params untouched
        blocked = learner.exit_learn(data, indices, lr=1e-3, target_kl=1e-12)
        self.assertEqual(int(jax.device_get(blocked['exit_accepted_batches'])), 0)
        for k in learner.params:
            np.testing.assert_array_equal(np.asarray(jax.device_get(learner.params[k])), before_params[k])

        # Normal exit_learn reduces KL while leaving critic params and moments bit-exact
        stats0 = learner.exit_learn(data, indices, lr=2e-4, target_kl=0.5)
        for _ in range(4):
            stats_n = learner.exit_learn(data, indices, lr=2e-4, target_kl=0.5)
        self.assertGreater(int(jax.device_get(stats0['exit_accepted_batches'])), 0)
        self.assertLess(float(jax.device_get(stats_n['exit_kl'])), float(jax.device_get(stats0['exit_kl'])))

        for k in learner.params:
            if k.startswith('critic.'):
                np.testing.assert_array_equal(np.asarray(jax.device_get(learner.params[k])), before_params[k])
                np.testing.assert_array_equal(np.asarray(jax.device_get(learner.m[k])), before_m[k])
                np.testing.assert_array_equal(np.asarray(jax.device_get(learner.v[k])), before_v[k])
        self.assertTrue(any(not np.array_equal(np.asarray(jax.device_get(learner.params[k])), before_params[k])
                            for k in learner.params if not k.startswith('critic.')))


if __name__ == '__main__':
    unittest.main()
