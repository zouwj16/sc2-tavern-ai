"""Batched offline counterpart of the released map's difficulty sampler.

Uses floating policy logits and exp, not Galaxy's fixed-point inference. The
action set, probability floor, top-eight ordering, random stream and quota match
N4DifficultySelect; map execution/failed commits are outside this evaluator.
"""
import torch


class DifficultySampler:
    def __init__(self, batch, level, device, *, first_round=3, max_changes=12,
                 candidates=12, log_floor=-13, temperature=80):
        if level not in range(1, 6):
            raise ValueError('Difficulty must be 1..5')
        self.strength = (level - 1) / 4
        self.first_round = first_round
        self.max_changes = max_changes
        self.candidates = candidates
        self.log_floor = log_floor
        self.temperature = temperature
        self.rng = 173 + (torch.arange(batch, device=device) % 8 + 1) * 997
        self.rounds = torch.zeros(batch, dtype=torch.int64, device=device)
        self.changes = torch.zeros_like(self.rounds)
        self.total_changes = torch.zeros_like(self.rounds)
        self.total_draws = torch.zeros_like(self.rounds)

    def select(self, logits, mask, rounds, done):
        best = logits.argmax(-1)
        if self.strength == 1:
            return best
        self.changes = torch.where(rounds != self.rounds, 0, self.changes)
        self.rounds = rounds.clone()
        ids = torch.arange(logits.shape[1], device=logits.device)
        development = (ids == 1) | (ids == 2) | ((ids >= 4) & (ids < 20))
        best_score = logits.gather(1, best[:, None])
        valid = mask & development[None] & (logits >= best_score + self.log_floor)
        ranked = logits.masked_fill(~valid, -torch.inf).argsort(dim=1, descending=True, stable=True)[:, :self.candidates]
        allowed = valid.gather(1, ranked)
        eligible = (~done) & (rounds >= self.first_round) & (self.changes < self.max_changes) & development[best] & (allowed.sum(1) >= 2)
        # Park-Miller is equivalent to the map's overflow-safe Schrage form.
        self.rng = torch.where(eligible, self.rng * 16807 % 2147483647, self.rng)
        draw = (self.rng % 65536).float() / 65536
        weights = ((logits.gather(1, ranked) - best_score) / self.temperature).clamp(-16, 12).exp() * allowed
        target = (draw - self.strength) / (1 - self.strength) * weights.sum(1)
        index = (target[:, None] >= weights.cumsum(1)).sum(1).clamp(max=self.candidates-1)
        sampled = ranked.gather(1, index[:, None]).squeeze(1)
        action = torch.where(eligible & (draw >= self.strength), sampled, best)
        changed = action != best
        self.changes += changed
        self.total_changes += changed
        self.total_draws += eligible
        return action
