"""Shared range increments and once-compiled, per-unit compound rewards."""
from types import MappingProxyType
from .unit_filters import LIFT_EXEMPT

PER_POINT = .1
SHRINK_SIZE = .05
FLYING_RANGE_MEAN = 2.0  # AI+13 uniform 1.0 .. 3.0; no scoring RNG.
RANGE = {11: 1., 36: 1., 40: .5}
RANGE_ONCE = {7: 2.5}
BIOLOGICAL_RANGE = 22
DEFAULTS = {5: .2, 7: .25, 11: .15, 22: .15, 36: .15, 40: .175}
UPGRADES = frozenset(DEFAULTS)


def compile_tables(rules):
    """Both hero variants share immutable catalog predicates, outside scoring."""
    from .shield_melee import metadata
    filters, combat = rules.unit_filters, metadata()
    tables = []
    for tank in (False, True):
        values = {u: {} for u in UPGRADES}
        for kind, data in rules.economy['units'].items():
            ranged = filters.ranged[kind]
            weapon = ranged or combat[kind]['melee']
            biological = filters.biological[kind]
            durability = bool(data['life_max'] or data['shields_max'])
            values[5][kind] = (.2 if filters.ground[kind] else
                               PER_POINT * FLYING_RANGE_MEAN if filters.air[kind] and ranged else 0.)
            values[7][kind] = (PER_POINT * RANGE_ONCE[7] if ranged else
                               .1 * durability + .1 * weapon)
            values[11][kind] = .05 * weapon + PER_POINT * RANGE[11] * ranged
            values[22][kind] = ((2 * PER_POINT - (0. if tank else .05))
                                if biological and ranged else 0.)
            values[36][kind] = SHRINK_SIZE * durability + PER_POINT * RANGE[36] * ranged
            values[40][kind] = .125 * weapon + PER_POINT * RANGE[40] * ranged
        tables.append(MappingProxyType({str(u): (DEFAULTS[u], MappingProxyType(v))
                                       for u, v in values.items()}))
    return tuple(tables)


def added_range(env, card, kind, counts):
    """Actual additive range, shared by conditional buffs and crowding."""
    filters = env.rules.unit_filters
    if not filters.ranged[kind]:
        return 0.
    active = env.attribute_upgrades
    result = sum(value * counts.get(u, 0) for u, value in RANGE.items() if u in active)
    result += sum(value for u, value in RANGE_ONCE.items() if counts.get(u) and u in active)
    if filters.biological[kind] and BIOLOGICAL_RANGE in active:
        result += 2. * counts.get(BIOLOGICAL_RANGE, 0)
    if counts.get(5) and 5 in active and filters.air[kind] and not filters.ground[kind]:
        result += FLYING_RANGE_MEAN
    if env.state.hero == '攻城坦克':
        from .hero24_rewards import tank_range
        result += tank_range(card)
    if env.state.hero == '星港' and (filters.air[kind] or kind in LIFT_EXEMPT or counts.get(5)):
        result += 1.
    return result + (1. if card.custom2 >= 8 else 0.)
