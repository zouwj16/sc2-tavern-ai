"""Hero-specific reward proxies, separate from the exact map modifiers.

Damage and durability retain the existing half weights. Range is assigned
0.10 per extra range on ranged units; it is a declared proxy, not measured
combat or a win-rate claim. Upgrade IDs are definition IDs, not buff enums.
"""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from .kerrigan_power import FORMS, unit_power, sacrifice_health
from .scoring import context_for
from .range_buffs import PER_POINT as RANGE_COEFFICIENT

NEGATIVE_UPGRADES = frozenset((12, 13, 22, 27))
TANK_REPLACED = NEGATIVE_UPGRADES | {28}


@lru_cache(maxsize=1)
def metadata():
    path = Path(__file__).parent/'data/hero24-combat.json'
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != path.with_suffix('.sha256').read_text('ascii').strip():
        raise ValueError('Second-cohort combat metadata fingerprint mismatch')
    return json.loads(raw)['units']


def tank_range(card):
    """Exact TankRange stacks; all four penalty-bearing upgrades are excluded."""
    return 1.5 * (sum(u not in NEGATIVE_UPGRADES for u in card.upgrades) // 2)


def tank_flat_bonus(env, card):
    """Replaces ordinary coefficients and the potential/sunshine pairing."""
    counts = context_for(env).card(card).upgrade_counts
    value = sum(coefficient * counts.get(upgrade, 0)
                for upgrade, coefficient in ((12, .2), (13, .2), (27, .25))
                if upgrade in env.attribute_upgrades)
    if counts.get(28):
        from .sunshine import bonus
        value += bonus(context_for(env).card(card))
    return value


def tank_unit_bonus(env, card):
    context = context_for(env)
    stats = context.card(card)
    passive = tank_range(card)
    if not passive:
        return 0.
    ranged, values = env.rules.unit_filters.ranged, context.unit_values
    result = 0.
    extra_health = None
    # One bounded pass, no temporary lists, catalog calls, or count-based
    # dilution. This equals base power times the eligible power proportion.
    for unit in stats.real_units:
        if unit.type is not None and ranged[unit.type]:
            value = values[unit.type]
            if unit.type in FORMS:
                if extra_health is None:
                    extra_health = sacrifice_health(env, card)
                value = unit_power(env, unit.type, env.rules.economy['units'][unit.type]['life_max'] + extra_health, unit_values=values, card=card)
            result += value * passive
    return RANGE_COEFFICIENT * result


def protocol():
    return dict(version='heroes24-rewards-v3', tank_negative_upgrade_ids=sorted(NEGATIVE_UPGRADES),
                zeratul_shield=100., zeratul_coverage_first=.5, zeratul_coverage_extra=.25,
                zeratul_coverage_cap=1., zeratul_shield_applications=1,
                tank_glass=.2, tank_heavy_armor=.2, tank_inner_potential=.25,
                tank_sunshine='sunshine-effective-vitals-linear-v1', tank_potential_requires_sunshine=False,
                range_per_point=RANGE_COEFFICIENT, range_scope='real ranged units; spine also biological',
                zealot_time_scale=1.2, zealot_power_bonus=.15,
                interpretation='economic proxy; not simulated combat')
