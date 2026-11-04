"""Shared-v4 PPG and online PQN; PPO remains the default execution path.

PPG uses the shared-encoder variant, a distinct auxiliary value head, and a
frozen pre-auxiliary policy as its cloning target. PQN has neither replay nor
a target network: fixed rollout Q(lambda) targets and epsilon-greedy sampling.
"""
import copy
import pickle
import zlib

import numpy as np
import torch

from .ppo_controls import exact_kl

DEFAULTS = dict(algorithm='ppo', ppg_policy_updates=4, ppg_aux_epochs=6,
                ppg_clone_coef=1., pqn_epsilon_start=1., pqn_epsilon_end=.05,
                pqn_epsilon_steps=10_000_000)


def validate(c):
    if c['algorithm'] not in ('ppo', 'ppg', 'pqn'):
        raise ValueError('Unknown algorithm')
    for key in ('ppg_policy_updates', 'ppg_aux_epochs', 'pqn_epsilon_steps'):
        if not isinstance(c[key], int) or isinstance(c[key], bool) or c[key] < 1:
            raise ValueError('Invalid ' + key)
    if not np.isfinite(c['ppg_clone_coef']) or c['ppg_clone_coef'] < 0:
        raise ValueError('Invalid cloning coefficient')
    if not 0 <= c['pqn_epsilon_end'] <= c['pqn_epsilon_start'] <= 1:
        raise ValueError('Invalid epsilon schedule')
    if c['algorithm'] == 'pqn' and c['reference_kl_coef']:
        raise ValueError('PQN does not use a PPO reference-policy loss')


def epsilon(c, steps):
    fraction = min(1., max(0., steps / c['pqn_epsilon_steps']))
    return c['pqn_epsilon_start'] + fraction * (c['pqn_epsilon_end'] - c['pqn_epsilon_start'])


def sample(dist, mask, c):
    if c.get('algorithm', 'ppo') != 'pqn':
        return dist.sample()
    greedy = dist.logits.argmax(-1)
    random_action = torch.multinomial(mask.float(), 1).squeeze(-1)
    explore = torch.rand(greedy.shape, device=greedy.device) < c['_pqn_epsilon']
    return torch.where(explore, random_action, greedy)


def q_selected(dist, maximum, actions):
    return maximum + dist.log_prob(actions) - dist.logits.amax(-1)


def q_lambda(rewards, maxima, dones, last, lam):
    """Undiscounted Q(lambda), with terminal and rollout truncation boundaries."""
    targets = np.empty_like(rewards, dtype=np.float32)
    carry = np.asarray(last, dtype=np.float32)
    next_q = carry
    for t in reversed(range(len(rewards))):
        carry = rewards[t] + (1. - dones[t]) * ((1. - lam) * next_q + lam * carry)
        targets[t] = carry
        next_q = maxima[t]
    return targets


class Phasic:
    """Compressed on-policy phase data are checkpointed with the auxiliary Adam.

    No observations are dropped/subsampled. Checkpoints retain compressed data;
    during an auxiliary phase, decoded rollouts and FP32 teacher log-probabilities
    are cached in host RAM and released afterwards. Targets remain those measured
    in the policy phase, and cloning uses the policy at phase completion.
    """
    def __init__(self, model, c, state=None):
        self.c = c
        self.optimizer = torch.optim.Adam(model.parameters(), lr=c['lr'], eps=1e-5)
        self.segments = []
        if state is not None:
            self.optimizer.load_state_dict(state['optimizer'])
            self.segments = state['segments']

    def state_dict(self):
        return dict(optimizer=self.optimizer.state_dict(), segments=self.segments)

    def append(self, prepared, returns):
        self.segments.append(zlib.compress(pickle.dumps((prepared, returns), protocol=5), level=1))

    def update(self, model, device, progress=None):
        if len(self.segments) < self.c['ppg_policy_updates']:
            return dict(ppg_buffer_rollouts=len(self.segments), ppg_aux_batches=0)
        teacher = copy.deepcopy(model).eval().requires_grad_(False)
        # deepcopy breaks cuDNN's contiguous GRU workspace; compact the fixed
        # teacher once rather than doing it again in every auxiliary batch.
        teacher.sequence.flatten_parameters()
        batches = samples = 0
        losses = []
        decoded = {}
        teacher_logits = {}
        model.aux_phase = True
        try:
            for epoch in range(self.c['ppg_aux_epochs']):
                for sid in np.random.permutation(len(self.segments)):
                    if sid not in decoded:
                        decoded[sid] = pickle.loads(zlib.decompress(self.segments[sid]))
                    prepared, targets = decoded[sid]
                    n = len(targets)
                    for start in range(0, n, self.c['minibatch']):
                        # Permute once per rollout/epoch, not independently per slice.
                        if start == 0: order = np.random.permutation(n)
                        ids = order[start:start+self.c['minibatch']]
                        batch = prepared.collate(ids, device)
                        if epoch == 0:
                            # Fill in the original shuffled minibatch order. This
                            # preserves RNG usage and needs no extra collation pass.
                            with torch.no_grad(): old, _ = teacher(batch)
                            old_logits = old.logits
                            if sid not in teacher_logits:
                                teacher_logits[sid] = torch.empty(
                                    (n, old_logits.shape[-1]), dtype=old_logits.dtype,
                                    device='cpu')
                            teacher_logits[sid][ids] = old_logits.cpu()
                        else:
                            old_logits = teacher_logits[sid][ids].to(device)
                        dist, value = model(batch)
                        target = torch.as_tensor(targets[ids], device=device)
                        kl = exact_kl(old_logits, dist.logits).mean()
                        aux = .5 * (model.aux_prediction - target).square().mean()
                        vf = .5 * (value - target).square().mean()
                        loss = aux + vf + self.c['ppg_clone_coef'] * kl
                        self.optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
                        self.optimizer.step()
                        batches += 1; samples += len(ids)
                        losses.append((aux.item(), vf.item(), kl.item()))
                        if progress: progress(epoch + 1, batches, samples)
                    del prepared
        finally:
            model.aux_phase = False
            model.aux_prediction = None
            decoded.clear()
            teacher_logits.clear()
        self.segments.clear()
        means = np.mean(losses, axis=0)
        return dict(ppg_buffer_rollouts=0, ppg_aux_batches=batches, ppg_aux_samples=samples,
                    ppg_aux_loss=float(means[0]), ppg_aux_value_loss=float(means[1]),
                    ppg_clone_kl=float(means[2]))
