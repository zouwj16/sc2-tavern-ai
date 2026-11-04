"""Compile immutable reward predicates and coefficient editions for CUDA."""
import numpy as np
from sc2shop.native.buff_rewards import compile_coefficients
from sc2shop.native.shield_melee import metadata, ground_only_types
from sc2shop.native.hero24_rewards import metadata as combat_metadata
from sc2shop.native.conditional_buffs import weapon_ranges
from sc2shop.native.crowd_diminishing import AVAILABLE_KINDS, enabled_kinds
from sc2shop.native.unit_filters import LIFT_EXEMPT
from sc2shop.native.hyperion_diminishing import FULL_COUNT


def card_reward_factors(rules, races=None, cards=None):
    """Template race, with a per-card override; generated cards use their own race."""
    from sc2shop.native.live_rules import CARD_RACES
    races,cards=races or {},cards or {}
    by_race=np.ones(4,np.float32)
    for name,value in races.items():by_race[CARD_RACES[name]]=value
    count=rules.schema['pool_size']
    values=np.ones(count+4,np.float32)
    for id,template in rules.templates.items():values[id]=cards.get(str(id),by_race[template.race])
    values[count:]=by_race
    return values


def compile_score_tables(rules, ids, parameters=None, coefficients=None):
    parameters, coefficients = parameters or {}, coefficients or {}
    count = len(ids) + 1
    meta = np.zeros((count, 8), np.float32)
    masks = np.zeros(count, np.uint64)
    crowd = np.zeros(count, np.int32)
    kinds = enabled_kinds(parameters)
    melee, combat, ranges, ground = metadata(), combat_metadata(), weapon_ranges(), ground_only_types()
    for kind, id in ids.items():
        base, slots = AVAILABLE_KINDS.get(kind, (0, 0))
        meta[id] = (ranges[kind], base, slots, combat[kind]['zeratul_shield_target'],
                    kind in ground, melee[kind]['anti_air'], kind in LIFT_EXEMPT,
                    melee[kind]['melee'])
        masks[id] = rules.unit_filters.combat_buff_masks[kind]
    crowd_ids = np.zeros(22, np.int32)
    for i, kind in enumerate(kinds):
        crowd[ids[kind]] = i + 1
        crowd_ids[i] = ids[kind]
    values = np.zeros((2, 4, 41, count), np.float32)
    compiled = np.zeros((2, 4, 41), np.int32)
    membership = np.zeros((2, 4, count), np.uint64)
    for tank in range(2):
        for race in range(4):
            table = compile_coefficients(coefficients, rules, race, '攻城坦克' if tank else '')
            for key, (default, units) in table.items():
                u = int(key)
                compiled[tank, race, u] = 1
                values[tank, race, u, 0] = default
                for kind, id in ids.items():
                    values[tank, race, u, id] = units.get(kind, default)
                    if kind in units:
                        membership[tank, race, id] |= np.uint64(1 << u)
            # Crystal is always scored even when no live patch mentions it.
            if '18' not in table:
                from sc2shop.native.void_crystal import COEFFICIENTS
                values[tank, race, 18, :] = .1
                for kind, value in COEFFICIENTS.items():
                    values[tank, race, 18, ids[kind]] = value
                    membership[tank, race, ids[kind]] |= np.uint64(1 << 18)
    airdrop = np.zeros(count, np.int32)
    for kind in coefficients.get('2', {}).get('units', {}):
        airdrop[ids[kind]] = 1
    params = np.array([parameters.get('kerrigan_queen_bonus', 15000.),
        parameters.get('kerrigan_health_soft_cap', 0.),
        parameters.get('kerrigan_health_excess_coefficient', 1.),
        parameters.get('nova_airdrop_range_threshold', 5.),
        parameters.get('nova_airdrop_long_coefficient', -.1),
        parameters.get('nova_airdrop_short_coefficient', np.nan), len(kinds),
        bool(coefficients.get('31', {}).get('units')), parameters.get('hyperion_full_count', FULL_COUNT)], np.float32)
    active = np.array([sum(1 << u for u in range(1, 41) if u not in (15, 25, 26, 38))], np.uint64)
    return dict(score_units=meta, combat_masks=masks, crowd_index=crowd, crowd_ids=crowd_ids,
                buff_coefficients=values, compiled_buffs=compiled, airdrop_overrides=airdrop,
                score_parameters=params, active_upgrades=active, buff_membership=membership)
