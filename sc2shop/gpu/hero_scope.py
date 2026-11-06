"""The same configured hero set for initial worlds, resets and evaluation."""


def hero_ids(profile):
    from sc2shop.native.heroes import IDS, supported_names
    return tuple(IDS[name] for name in supported_names(profile))


def hero_mask(profile):
    return sum(1 << (hero - 1) for hero in hero_ids(profile))


def balanced_heroes(profile, count):
    ids = hero_ids(profile)
    return [ids[i % len(ids)] for i in range(count)]


def validate_model_scope(weights, profile):
    """Import boundary: never alias an unsupported hero to the final embedding."""
    if 'hero.weight' in weights and max(hero_ids(profile)) >= weights['hero.weight'].shape[0]:
        raise ValueError('Checkpoint has no embedding for the requested hero; initialize a new task with expanded hero weights')
    for key in ('hero_kind.weight','hero_local.weight','film_table.weight'):
        if key in weights and weights[key].shape[0] != weights['hero.weight'].shape[0]:
            raise ValueError('Hero readout vocabulary differs from hero embeddings')
    if max(hero_ids(profile))>=50 and 'hero_memory_encoder.weight' not in weights:
        raise ValueError('New heroes require exact science, inventory and Adun observations; initialize a new heroes63 task')


def prepare_hero_slots(checkpoint):
    """New-task weights only: bring a heroes63-protocol checkpoint to all 64 hero IDs.

    Teachers trained before Zagara have 63 hero slots (64 embedding rows); a zero
    row is appended for Zagara, every other tensor is kept exactly. Optimizer,
    worlds and RNG are never migrated. Older observation protocols are refused.
    """
    import torch
    old = checkpoint['model']
    if ('hero.weight' not in old or 'hero_memory_encoder.weight' not in old
            or old['hero_memory_encoder.weight'].shape[1] != 308):
        raise ValueError('Expected a heroes63-protocol GPU entity checkpoint')
    rows = old['hero.weight'].shape[0]
    if rows == 65:
        return checkpoint, None
    if rows != 64:
        raise ValueError('Unexpected hero embedding vocabulary: %d rows' % rows)
    expanded = dict(old)
    expanded['hero.weight'] = torch.cat((old['hero.weight'], torch.zeros_like(old['hero.weight'][:1])))
    for key in ('hero_kind.weight','hero_local.weight','film_table.weight'):
        if key in old:
            if old[key].shape[0] != rows:raise ValueError('Hero readout vocabulary differs from hero embeddings')
            expanded[key] = torch.cat((old[key],torch.zeros_like(old[key][:1])))
    architecture = dict(checkpoint['architecture'], hero_count=64,
                        parameters=sum(v.numel() for v in expanded.values()))
    return dict(checkpoint, model=expanded, architecture=architecture), dict(
        kind='heroes63-to64-weights-only', original_tensors_exact=True, new_hero_row_zero=True,
        new_optimizer_and_worlds=True)
