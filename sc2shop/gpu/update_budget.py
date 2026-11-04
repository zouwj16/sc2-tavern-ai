"""Opt-in fixed-rollout-update budgets for paired training experiments."""
import math


class UpdateBudget:
    def __init__(self, config):
        for key in ('max_updates', 'evaluation_updates', 'checkpoint_updates'):
            value = config.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(key+' must be a positive integer for fixed-update training')
        self.total = config['max_updates']
        self.evaluation = config['evaluation_updates']
        self.checkpoint = config['checkpoint_updates']
        self.reference_decay = config.get('reference_decay_updates',0)
        if self.total < 2 or self.total % self.evaluation:
            raise ValueError('max_updates must be >=2 and divisible by evaluation_updates')
        if config.get('value_warmup') or config.get('resume_checkpoint') or config.get('stage_continuation'):
            raise ValueError('Fixed-update comparisons require fresh PPO from weights, without value warmup')

    def active(self, completed):
        return completed < self.total

    def exit_reason(self, completed, deadline, now):
        if not self.active(completed):
            return 'budget_complete'
        if deadline is not None and now >= deadline:
            return 'user_stop'
        return None

    def scalars(self, profile, completed):
        progress = min(1., max(0., completed / (self.total - 1)))
        start, end = profile['entropy'], profile.get('entropy_final', profile['entropy'])
        entropy = start ** (1-progress) * end ** progress
        lr = profile['lr'] + (profile.get('lr_final', profile['lr'])-profile['lr'])*progress
        reference = profile.get('reference_kl_coef', 0.) * (max(0.,1-completed/self.reference_decay) if self.reference_decay else 1.)
        if not all(math.isfinite(x) for x in (entropy, lr, reference)):
            raise ValueError('Non-finite fixed-update schedule')
        return dict(progress=progress, entropy=entropy, lr=lr, reference=reference)

    @staticmethod
    def due(completed, interval):
        return completed > 0 and completed % interval == 0
