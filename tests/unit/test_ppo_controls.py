import unittest

import torch

from sc2shop.rl.algorithms.ppo_controls import (
    DEFAULTS, exact_kl, make_reference, reference_weight, validate,
)


class PPOControlsTests(unittest.TestCase):
    def test_masked_kl_matches_distribution_and_has_policy_gradient(self):
        old = torch.tensor([[1., -1., -float('inf')], [0., 0., -float('inf')]])
        logits = torch.tensor([[0., 1., -float('inf')], [1., 0., -float('inf')]], requires_grad=True)
        before = torch.distributions.Categorical(logits=old)
        after = torch.distributions.Categorical(logits=logits)
        actual = exact_kl(before.logits, after.logits)
        expected = torch.distributions.kl_divergence(before, after)
        torch.testing.assert_close(actual, expected)
        actual.mean().backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad[:, :2].abs().sum().item(), 0.)
        self.assertEqual(logits.grad[:, 2].abs().sum().item(), 0.)

    def test_reference_survives_resume_without_following_current_policy(self):
        config = dict(DEFAULTS, reference_kl_coef=.5)
        model = torch.nn.Linear(3, 2)
        rng = torch.get_rng_state().clone()
        reference = make_reference(model, config)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(all(not p.requires_grad for p in reference.parameters()))
        expected = {k: v.clone() for k, v in reference.state_dict().items()}
        with torch.no_grad():
            model.weight.add_(1.)
        restored = make_reference(model, config, {'reference_model': expected})
        for key, value in restored.state_dict().items():
            torch.testing.assert_close(value, expected[key])
        self.assertFalse(torch.equal(restored.weight, model.weight))
        with self.assertRaises(ValueError):
            make_reference(model, config, {})

    def test_schedule_is_update_based_and_disabled_by_default(self):
        self.assertIsNone(make_reference(torch.nn.Linear(2, 2), DEFAULTS))
        config = dict(DEFAULTS, reference_kl_coef=.5, reference_kl_decay_updates=100)
        self.assertEqual(reference_weight(config, 0), .5)
        self.assertEqual(reference_weight(config, 50), .25)
        self.assertEqual(reference_weight(config, 100), 0.)
        self.assertEqual(reference_weight(config, 200), 0.)
        validate(config)
        with self.assertRaises(ValueError):
            validate(dict(config, reference_kl_coef=float('nan')))


if __name__ == '__main__':
    unittest.main()
