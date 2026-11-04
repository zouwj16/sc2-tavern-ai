"""Explicit environment selection; historical configs always mean legacy."""


def backend_name(config):
    backend = config.get('backend', 'legacy')
    if backend not in ('native', 'legacy'):
        raise ValueError('Unknown environment backend: '+str(backend))
    return backend


def make_environment(config):
    options = dict(config)
    backend = backend_name(options)
    options.pop('backend', None)
    options.pop('training_seed_mapping', None)
    components = options.pop('reward_components', None)
    if backend == 'native':
        from .native_environment import NativeTrainingEnv
        options.pop('bootstrap_cache', None)  # Legacy interpreter cache only.
        live = options.pop('live_rules_enabled', False)
        effective = options.pop('live_rules_effective', None)
        # Formal evaluation pins permanent scoring through a live-rules document.
        scored = options.pop('evaluation_scoring_protocol', None) is not None
        if live or scored:
            from .live_environment import LiveTrainingEnv
            environment = LiveTrainingEnv(live_rules_effective=effective, **options)
        else:
            environment = NativeTrainingEnv(**options)
        if components:
            from .reward_channels import RewardChannels
            environment = RewardChannels(environment, components)
        return environment
    from .environment import TrainingEnv
    return TrainingEnv(**options)


def current_round(env):
    if hasattr(env, 'state'):
        return env.state.round
    return env.runtime.get('gv_回合数')
