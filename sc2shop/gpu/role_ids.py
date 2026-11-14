"""Append exact, ordered fusion identities without resetting a PPO checkpoint."""
import copy

MIGRATION = 'ordered-role-ids-v1'
ARTANIS_GUARD_ROLE_ID = 300  # Reserved observation role, never a shop template.
ENCODING = 'rich-countdense-menu-roles'
PARAMETER = 'role_projection.weight'


def migrate(checkpoint):
    """Return a new full checkpoint; the source and every existing tensor stay intact.

    Shared template embeddings are concatenated in role order, then projected by
    a new zero matrix. Existing float features remain auxiliary inputs, never the
    source of the exact IDs. Zero projection gives the old policy at migration
    while its nonzero gradient lets PPO learn the additional categorical input.
    """
    import torch
    architecture = checkpoint['architecture']
    if architecture.get('observation_encoding') != 'rich-countdense-menu' or '-roleids-' in architecture['kind']:
        raise ValueError('Ordered-role migration requires a rich-countdense-menu source')
    if not architecture['kind'].startswith('gpu-entity-'):
        raise ValueError('Ordered roles require an entity policy')
    if PARAMETER in checkpoint['model']:
        raise ValueError('Source already contains ordered role parameters')
    required = ('jax_learner', 'optimizer', 'worlds', 'torch_rng', 'cuda_rng', 'applied_profile')
    if any(key not in checkpoint for key in required):
        raise ValueError('Ordered-role resume requires a full PPO checkpoint')
    result = dict(checkpoint)
    projection = checkpoint['model']['entity.0.weight'].new_zeros(
        (checkpoint['model']['entity.0.weight'].shape[0], 4*checkpoint['model']['template.weight'].shape[1]))
    result['model'] = dict(checkpoint['model'], **{PARAMETER: projection})
    learner = dict(checkpoint['jax_learner'])
    for name in ('params', 'm', 'v', 'reference_params'):
        if name in learner:
            learner[name] = dict(learner[name], **{PARAMETER: torch.zeros_like(projection)})
    result['jax_learner'] = learner
    # Torch's optimizer is retained for the checkpoint contract; PPO uses JAX Adam.
    optimizer = copy.deepcopy(checkpoint['optimizer'])
    if len(optimizer['param_groups']) != 1:
        raise ValueError('Expected the single PPO optimizer parameter group')
    ids = optimizer['param_groups'][0]['params']
    if len(ids) != len(checkpoint['model']):
        raise ValueError('Unexpected optimizer/model parameter ordering')
    ids.append(max(ids, default=-1)+1)
    result['optimizer'] = optimizer
    result['architecture'] = dict(architecture,
        kind=architecture['kind'].replace('gpu-entity-', 'gpu-entity-roleids-', 1),
        observation_encoding=ENCODING,
        parameters=sum(t.numel() for t in result['model'].values()))
    result['applied_profile'] = dict(checkpoint['applied_profile'], gpu_observation_encoding=ENCODING)
    if 'gpu_live_control' in checkpoint:
        result['gpu_live_control'] = copy.deepcopy(checkpoint['gpu_live_control'])
        result['gpu_live_control']['base']['gpu_observation_encoding'] = ENCODING
    result['observation_migration'] = dict(kind=MIGRATION, source_architecture=architecture,
        added_parameter=PARAMETER, initialization='zero projection; existing card embedding shared',
        integer_shape=[7, 4], order='board slot, then primary/consumed role order',
        existing_parameters_and_moments_preserved=True, worlds_and_rng_preserved=True)
    return result
