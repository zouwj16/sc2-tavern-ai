"""Optional frozen-policy guidance and full-distribution PPO diagnostics."""
import copy
import math

import numpy as np
import torch


DEFAULTS = dict(reference_kl_coef=0., reference_kl_decay_updates=1000,
                kl_probe_states=0)


def validate(config):
    coefficient = config['reference_kl_coef']
    if not math.isfinite(coefficient) or coefficient < 0:
        raise ValueError('reference_kl_coef must be finite and nonnegative')
    if config['reference_kl_decay_updates'] < 1 or config['kl_probe_states'] < 0:
        raise ValueError('Invalid reference decay or KL probe size')


def exact_kl(old_log_probs, new_log_probs):
    """KL(old || new); policy logits are normalized and share legal masks."""
    probability = old_log_probs.exp()
    difference = torch.where(probability > 0, old_log_probs - new_log_probs,
                             torch.zeros_like(old_log_probs))
    return (probability * difference).sum(-1)


def reference_weight(config, update):
    return config['reference_kl_coef'] * max(0., 1. - update / config['reference_kl_decay_updates'])


def make_reference(model, config, checkpoint=None):
    if not config['reference_kl_coef']:
        return None
    reference = copy.deepcopy(model).eval().requires_grad_(False)
    if checkpoint is not None:
        if 'reference_model' not in checkpoint:
            raise ValueError('Guided PPO resume requires the saved frozen reference')
        reference.load_state_dict(checkpoint['reference_model'])
    return reference


@torch.no_grad()
def reference_predictions(reference, storage, collate, device, batch_size):
    return torch.cat([reference(collate(storage[start:start + batch_size], device))[0].logits
                      for start in range(0, len(storage), batch_size)])


@torch.no_grad()
def prepare_probe(model, storage, collate, device, count):
    if not count:
        return None
    indices = np.linspace(0, len(storage) - 1, min(count, len(storage)), dtype=int)
    batch = collate([storage[i] for i in indices], device)
    return batch, model(batch)[0].logits.detach().clone()


@torch.no_grad()
def finish_probe(model, probe, reference=None):
    if probe is None:
        return {}
    batch, previous = probe
    current = model(batch)[0].logits
    kl = exact_kl(previous, current)
    result = dict(post_update_full_kl=kl.mean().item(), post_update_full_kl_max=kl.max().item(),
                  kl_probe_count=len(kl))
    if reference is not None:
        result['reference_full_kl'] = exact_kl(reference(batch)[0].logits, current).mean().item()
    return result
