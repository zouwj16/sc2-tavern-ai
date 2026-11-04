"""Exact hero modifiers and an explicitly separate economy reward proxy.

This environment does not simulate combat. The battery proxy uses the user's
user-selected +20% power estimate; it is not a win-rate estimate.
"""
from functools import lru_cache
from pathlib import Path
import hashlib
import json
from .scoring import context_for
from . import zeratul_shield


@lru_cache(maxsize=1)
def metadata():
    path = Path(__file__).parent / 'data/hero-combat-v1.json'
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != path.with_suffix('.sha256').read_text('ascii').strip():
        raise ValueError('Hero combat metadata fingerprint mismatch')
    return json.loads(raw)


def modifiers(env, unit_type, elapsed=0., *, ground=None):
    """Multipliers compose multiplicatively with existing card upgrades.

    ``ground`` is the effective plane supplied by card-aware reward callers.
    """
    name = env.state.hero
    if ground is None:
        ground = env.rules.unit_filters.ground[unit_type]
    points = env.state.hero_state['forge_points']
    return dict(life=1.4 if name == '蟑螂' else 1 + .005 * points if name == '锻炉' and ground else 1.,
                shields=1.4 if name == '蟑螂' else 1.,
                damage=1 + .005 * points if name == '锻炉' and ground else 1.,
                invulnerable=name == '护盾电池' and 20 <= elapsed < 28,
                time_scale=1.2 if name == '狂热者' else 1.)


def bonus(env, card):
    return _hero_bonus(env, card) + zeratul_shield.shield_bonus(env, card)


def _hero_bonus(env, card):
    if env.state.hero == '星港':
        from .unit_filters import LIFT_EXEMPT
        stats=context_for(env).card(card)
        filters=env.rules.unit_filters
        return .1*sum(context_for(env).unit_values[u.type] for u in stats.real_units
                      if filters.ranged[u.type] and (filters.air[u.type] or u.type in LIFT_EXEMPT or stats.upgrade_counts.get(5)))
    if env.state.hero == '攻城坦克':
        from .hero24_rewards import tank_unit_bonus
        return tank_unit_bonus(env, card)
    if env.state.hero == '狂热者':
        from .power_buffs import attribute_multiplier
        from .kerrigan_power import scoring_base
        # Time scale is approximated as +20% output, half-weighted.
        return .15 * scoring_base(env, card) * attribute_multiplier(env, card)
    if env.state.hero not in ('蟑螂', '锻炉', '护盾电池'):
        return 0.
    context = context_for(env)
    stats = context.card(card)
    result = 0.
    crystal_count=stats.upgrade_counts.get(18,0) if 18 in env.attribute_upgrades else 0
    crystal_result=0.
    flat_result=0.
    if crystal_count:
        from .void_crystal import parameters
        crystal_default,crystal_units=parameters(stats)
    if stats.flat_buff_coefficients:
        from .buff_rewards import adjustment,unit_adjustment
    for unit in stats.real_units:
        data = env.rules.economy['units'][unit.type]
        total = data['life_max'] + data['shields_max']
        if not total:
            continue
        effect = modifiers(env, unit.type, ground=env.rules.unit_filters.ground[unit.type])
        durability = (data['life_max'] * effect['life'] + data['shields_max'] * effect['shields']) / total
        if env.state.hero == '护盾电池':
            # Half-weight durability converts this to +20% equivalent power.
            durability = 1.4
        # Preserve the durability half-weight used by the development proxy.
        multiplier = .5 * (effect['damage'] - 1.) + .5 * (durability - 1.)
        value=context.unit_values[unit.type]*multiplier
        result += value
        if crystal_count:crystal_result+=value*crystal_units.get(unit.type,crystal_default)
        if stats.flat_buff_coefficients:flat_result+=value*unit_adjustment(stats,unit.type)
    from .power_buffs import attribute_multiplier
    coefficient=attribute_multiplier(env,card)
    if crystal_count:
        from .void_crystal import bonus
        base=stats.base()
        coefficient-=bonus(stats)/base if base else 0.
    if stats.flat_buff_coefficients:
        base=stats.base()
        coefficient-=adjustment(stats)/base if base else 0.
    return result*coefficient+crystal_count*crystal_result+flat_result
