"""GPU-resident online Expert Iteration (ExIt) over batched stochastic PUCT.

Samples a fixed-size batch of high-uncertainty live worlds from the PPO rollout's
bootstrap state, runs batched GPU PUCT (``ParallelSearch``) with exact ``PREDICT_CHUNK``
leaf batches, builds a shrinkage-stabilized Gumbel-style improved policy target, and
writes ``(obs, target_probs)`` into a GPU ring buffer for lightweight JAX KL updates.
"""
import time


def improved_policy_from_search(root_logits, root_mask, visits, total, root_value, *,
                                beta=4.0, visit_shrinkage=4.0, advantage_clip=2.0):
    """Build a smooth, monotonic improved policy from pooled PUCT root statistics.

    Uses visit-shrunk Q advantages ``(N / (N + n0)) * (Q - V_search)`` added to
    the root policy log-probabilities so noisy 1-visit rollouts are damped and
    ties collapse back to the current policy instead of injecting noise.
    """
    import torch
    logits = root_logits.float().masked_fill(~root_mask, -1e9)
    log_prior = logits.log_softmax(-1)
    visited = visits > 0
    total_visits = visits.sum(-1)
    q = torch.where(visited, total / visits.clamp_min(1).float(), root_value[:, None])
    v_search = torch.where(
        total_visits > 0,
        (q * visits.float()).sum(-1) / total_visits.clamp_min(1).float(),
        root_value,
    )
    shrink = visits.float() / (visits.float() + visit_shrinkage)
    advantage = torch.where(visited, shrink * (q - v_search[:, None]), torch.zeros_like(q))
    advantage = advantage.clamp(-advantage_clip, advantage_clip)
    improved_logits = (log_prior + beta * advantage).masked_fill(~root_mask, -1e9)
    target_probs = improved_logits.softmax(-1)

    # Diagnostics: how often PUCT's top-visited move differs from raw argmax, and its Q gain.
    policy_action = logits.argmax(-1)
    search_action = (visits.float() + log_prior.exp() * 1e-4).argmax(-1)
    valid = total_visits >= 16
    q_policy = q.gather(1, policy_action[:, None]).squeeze(1)
    q_search = q.gather(1, search_action[:, None]).squeeze(1)
    q_gain = (q_search - q_policy)[valid]
    disagree = (search_action != policy_action)[valid].float()
    return target_probs, valid, dict(
        valid_roots=int(valid.sum()),
        disagree_rate=float(disagree.mean()) if valid.any() else 0.0,
        q_gain=float(q_gain.mean()) if valid.any() else 0.0,
    )


class ExitReplay:
    """Device-resident circular FIFO storing searched observations and improved policy targets."""

    def __init__(self, env, capacity=32768):
        import torch
        self.capacity = int(capacity)
        # Allocate flat (capacity, width) buffers matching env.observation dtypes (never multiply by env.batch).
        self.obs = tuple(
            torch.empty((self.capacity, x.shape[-1]), device=x.device, dtype=x.dtype)
            for x in env.observation
        )
        self.targets = torch.empty((self.capacity, 65), device=env.state.device, dtype=torch.float32)
        self.cursor = 0
        self.size = 0

    def append(self, obs, targets):
        import torch
        n = int(targets.shape[0])
        if n <= 0:
            return
        if n >= self.capacity:
            obs = tuple(x[-self.capacity:] for x in obs)
            targets = targets[-self.capacity:]
            n = self.capacity
        first = min(n, self.capacity - self.cursor)
        end = self.cursor + first
        for buf, src in zip(self.obs, obs):
            buf[self.cursor:end].copy_(src[:first])
        self.targets[self.cursor:end].copy_(targets[:first])
        rem = n - first
        if rem > 0:
            for buf, src in zip(self.obs, obs):
                buf[:rem].copy_(src[first:])
            self.targets[:rem].copy_(targets[first:])
        self.cursor = (self.cursor + n) % self.capacity
        self.size = min(self.capacity, self.size + n)

    def jax_view(self):
        import jax
        return tuple(jax.dlpack.from_dlpack(x.detach()) for x in (*self.obs, self.targets))


class OnlineExit:
    """Periodic GPU PUCT search + replay buffer feeding lightweight KL updates into PPO."""

    def __init__(self, env, predict, build_directory, spec):
        import torch
        from .search import ParallelSearch, fork_storage
        self.spec = dict(spec)
        self.batch = int(spec.get('batch', 512))
        self.parallel = int(spec.get('parallel', 4))
        self.simulations = int(spec.get('simulations', 32))
        self.depth = int(spec.get('depth', 4))
        self.chance = int(spec.get('chance', 2))
        self.topk = int(spec.get('topk', 5))
        self.prior_floor = float(spec.get('prior_floor', 0.01))
        self.exploration = float(spec.get('exploration', 0.5))
        self.transition_block = int(spec.get('transition_block', 1))
        self.confidence = float(spec.get('confidence', 0.90))
        self.beta = float(spec.get('beta', 4.0))
        self.visit_shrinkage = float(spec.get('visit_shrinkage', 4.0))
        self.advantage_clip = float(spec.get('advantage_clip', 2.0))
        self.interval = max(1, int(spec.get('interval', 1)))
        self.updates_per_step = max(1, int(spec.get('updates', 4)))
        self.minibatch = int(spec.get('minibatch', 2048))
        self.min_buffer = int(spec.get('min_buffer', max(4096, self.minibatch * 2)))
        self.lr_scale = float(spec.get('lr_scale', 0.25))
        self.target_kl = float(spec.get('target_kl', 0.02))
        self.capacity = int(spec.get('capacity', 32768))

        self.work = fork_storage(env, self.batch)
        self.engine = ParallelSearch(
            self.work, predict, build_directory,
            parallel=self.parallel, simulations=self.simulations, depth=self.depth,
            chance=self.chance, topk=self.topk, prior_floor=self.prior_floor,
            exploration=self.exploration, transition_block=self.transition_block,
            confidence=1.01,
        )
        self.replay = ExitReplay(env, self.capacity)
        import ctypes as C
        self.engine.inner.library.search_done_offset.restype = C.c_size_t
        self.done_column = self.engine.inner.library.search_done_offset() // 4
        self.calls = 0

    def _select_indices(self, env, logits, mask):
        import torch
        probs = logits.float().softmax(-1)
        top2 = probs.topk(2, dim=-1).values
        done = env.state.view(torch.int32)[:, self.done_column] != 0
        uncertain = (~done) & (mask.sum(-1) > 1) & (top2[:, 0] < self.confidence) & (top2[:, 1] >= self.prior_floor)
        candidates = uncertain.nonzero().flatten()
        n_cand = int(candidates.numel())
        if n_cand >= self.batch:
            perm = torch.randperm(n_cand, device=candidates.device)[:self.batch]
            return candidates[perm], n_cand
        # Fallback: include remaining non-done multi-action states so search batch stays constant (no JAX recompile).
        fallback = ((~done) & (mask.sum(-1) > 1)).nonzero().flatten()
        n_fb = int(fallback.numel())
        if n_fb == 0:
            return None, 0
        if n_cand > 0:
            need = self.batch - n_cand
            extra = fallback[torch.randint(n_fb, (need,), device=fallback.device)]
            return torch.cat((candidates, extra), 0), n_cand
        return fallback[torch.randint(n_fb, (self.batch,), device=fallback.device)], 0

    def search_and_store(self, trainer):
        """Run one fixed-shape GPU PUCT batch on live uncertain worlds and append to replay."""
        import torch
        obs = getattr(trainer, 'bootstrap_obs', None)
        logits = getattr(trainer, 'bootstrap_logits', None)
        value = getattr(trainer, 'bootstrap_value', None)
        if obs is None or logits is None or value is None:
            return dict(exit_search_seconds=0.0, exit_candidates=0, exit_valid_roots=0,
                        exit_disagree_rate=0.0, exit_q_gain=0.0, exit_buffer_size=self.replay.size)
        started = time.perf_counter()
        indices, n_cand = self._select_indices(trainer.env, logits, obs[3])
        if indices is None:
            return dict(exit_search_seconds=0.0, exit_candidates=0, exit_valid_roots=0,
                        exit_disagree_rate=0.0, exit_q_gain=0.0, exit_buffer_size=self.replay.size)
        self.work.state.copy_(trainer.env.state[indices])
        root_logits = logits[indices].contiguous()
        root_value = value[indices].contiguous()
        root_mask = obs[3][indices]
        self.engine.decide(root_output=(root_logits, root_value))
        visits = self.engine.arrays['visits'][:, 0].view(self.batch, self.parallel, 65).sum(1)
        total = self.engine.arrays['total'][:, 0].view(self.batch, self.parallel, 65).sum(1)
        target_probs, valid, stats = improved_policy_from_search(
            root_logits, root_mask, visits, total, root_value,
            beta=self.beta, visit_shrinkage=self.visit_shrinkage, advantage_clip=self.advantage_clip,
        )
        if stats['valid_roots'] > 0:
            sel = indices[valid]
            sel_obs = tuple(x[sel] for x in obs)
            self.replay.append(sel_obs, target_probs[valid])
        torch.cuda.synchronize()
        self.calls += 1
        return dict(
            exit_search_seconds=time.perf_counter() - started,
            exit_candidates=n_cand,
            exit_valid_roots=stats['valid_roots'],
            exit_disagree_rate=stats['disagree_rate'],
            exit_q_gain=stats['q_gain'],
            exit_buffer_size=self.replay.size,
        )

    def update(self, trainer, current_lr):
        """Run lightweight KL updates from the GPU ExIt replay buffer."""
        import torch
        import jax
        if self.replay.size < self.min_buffer:
            return dict(exit_update_seconds=0.0, exit_kl=0.0, exit_policy_kl=0.0, exit_accepted_batches=0)
        started = time.perf_counter()
        indices = torch.randint(self.replay.size, (self.updates_per_step, self.minibatch),
                                device=trainer.env.state.device, dtype=torch.int32)
        stats = trainer.learner.exit_learn(
            self.replay.jax_view(),
            jax.dlpack.from_dlpack(indices),
            lr=current_lr * self.lr_scale,
            target_kl=self.target_kl,
        )
        trainer.learner.copy_to_policy(trainer.model)
        torch.cuda.synchronize()
        stats = {k: float(v) for k, v in jax.device_get(stats).items()}
        return dict(
            exit_update_seconds=time.perf_counter() - started,
            exit_kl=stats['exit_kl'],
            exit_policy_kl=stats['exit_policy_kl'],
            exit_grad_norm=stats['exit_grad_norm'],
            exit_accepted_batches=int(round(stats['exit_accepted_batches'])),
        )
