"""A policy worker exclusively owns an environment between returned masks.

The returned mask and score remain valid until the next action. Reset/restore
and external edits must call invalidate(); policy actions need no revalidation.
"""


class PolicyStepper:
    def __init__(self, env, _invalid_action=None, *, compute_reward=True, reuse_scores=True):
        self.env = env
        self.mask = None
        self.score_cache = {} if reuse_scores else None
        self._step_options = dict(compute_reward=compute_reward, score_cache=self.score_cache) if getattr(env, 'supports_step_requests', False) else {}
        self._invalidate_scores = getattr(env, 'invalidate_step_scores', None)

    def invalidate(self, observation):
        if self.score_cache is not None:
            self.score_cache.clear()
        if self._invalidate_scores is not None:self._invalidate_scores()
        self.mask = observation['mask']

    def step(self, index):
        index = int(index)
        # Policy actions already come from this environment's exact mask.
        try:
            result = self.env._step(self.env.actions[index], **self._step_options)
        except BaseException:
            if self.score_cache is not None:
                self.score_cache.clear()
            raise
        self.mask = result[0]['mask']
        return result
