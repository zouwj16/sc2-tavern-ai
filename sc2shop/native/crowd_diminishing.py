"""Army-wide, reward-only diminishing returns for short-range ground units that block each other.

Each unit takes ``(radius / 0.625)**2 * (6 / range)`` frontage slots (Stalker = 1),
rounded to 0.25. Card upgrades that add range or change size scale the slots
with the unit's actual range and radius; this is independent of the range power
bonus. Up to ``START`` slots score normally; past it each further slot's weight
decays smoothly from 1 toward ``FLOOR`` with scale ``SCALE``.

Crowding is across cards, upgrades are within a card: the discount scales the
pool kinds' unit values for the whole read, so every unit of a kind keeps the
same fraction on any card, and each card's own upgrades (biological, ranged or
any other per-unit rule) then score the discounted values as usual. Other units
keep their values. Supersedes the Stalker-only rule.
"""
from collections import Counter
from itertools import groupby
import math

from .scoring import context_for, undiscounted_card_power
from .state import Card

START = 60
FLOOR = .2
SCALE = 30.
PROTOCOL = 'ground-crowd-smooth60-v2'

# unit: (base weapon range, slots at base range and size)
KINDS = {
    'Roach': (4, 1.), 'PrimalRoach': (4, 1.), 'RoachCorpser': (4, 1.),
    'Hydralisk': (5, 1.25), 'PrimalHydralisk': (5, 1.5), 'HunterKiller': (6, .75),
    'Ravager': (6, 1.5), 'Ravager2': (8, 1.),
    'Stalker': (6, 1.), 'StalkerPurifier': (6, 1.), 'StalkerShadows': (6, 1.), 'TaldarimStalker': (6, 1.),
    'Dragoon': (5, 1.25), 'Immortal': (6, 1.5), 'Adept': (4, 1.), 'AdeptElite': (5, .75),
    'Goliath': (6, 1.25), 'Goliath2': (6, 1.25), 'SpartanCompany': (6, 1.25),
    'Cyclone': (5, 1.75),
}
AVAILABLE_KINDS = dict(KINDS, WarHound=(6, 1.75), WarHoundElite=(6, 1.25))


def enabled_kinds(parameters):
    return {kind: geometry for kind, geometry in AVAILABLE_KINDS.items()
            if parameters.get('crowd_enabled_' + kind, kind in KINDS)}
FLY = 5  # ground units become air units
SIZE = {13: 1.15, 36: .85}


def effective(slots):
    """Integral of the per-slot weight: 1 up to START, then FLOOR + (1 - FLOOR) * exp(-x / SCALE)."""
    if slots <= START:
        return slots
    x = slots - START
    return START + FLOOR * x + (1. - FLOOR) * SCALE * (1. - math.exp(-x / SCALE))


def card_slots(env, card, kind, stacks=None):
    """Frontage slots of one ``kind`` unit on ``card``; zero once the card flies."""
    if stacks is None:
        stacks = _stacks(env, card)
    if stacks.get(FLY, 0):
        return 0.
    base, slots = AVAILABLE_KINDS[kind]
    from .range_buffs import added_range
    extra = added_range(env, card, kind, stacks)
    for u, scale in SIZE.items():
        if stacks.get(u, 0):
            slots *= scale ** (2 * stacks[u])
    return slots * base / (base + extra)


def _stacks(env, card):
    """{active upgrade: stacks}"""
    active = getattr(env, 'attribute_upgrades', ())
    stacks = {}
    for u in card.upgrades:
        if u in active:
            stacks[u] = stacks.get(u, 0) + 1
    return stacks


def entries(env):
    found = [c for c in env.state.board[1:] if c is not None]
    if env.state.hero in ('干扰者','王虫') and env.state.temporary_units:
        found.append(Card(0, '临时援军', 0, 3, 5, 0, env.state.temporary_units, [], ''))
    return found


def occupancy(env, kinds=None):
    """[(card, {kind: (count, slots)})] for every card with pool units."""
    if kinds is None:
        kinds = getattr(env, 'live_crowd_kinds', KINDS)
    result = []
    for card in entries(env):
        counts = {}
        for unit in card.units:
            if not unit.phantom and unit.type in kinds:
                counts[unit.type] = counts.get(unit.type, 0) + 1
        if not counts:
            continue
        stacks = _stacks(env, card)
        groups = {kind: (n, n * card_slots(env, card, kind, stacks)) for kind, n in counts.items()}
        groups = {kind: g for kind, g in groups.items() if g[1] > 0}
        if groups:
            result.append((card, groups))
    return result


def factors(env, values, kinds=None):
    """{kind: kept fraction of its unit value}; empty while the pool fits in START."""
    slots = Counter()
    for _, groups in occupancy(env, kinds):
        for kind, (_, s) in groups.items():
            slots[kind] += s
    if sum(slots.values()) <= START:
        return {}
    # The most valuable kinds take the full-value slots first; equal values share
    # a fraction, so adding a weaker unit never lowers a stronger one's value.
    result, position = {}, 0.
    for _, tied in groupby(sorted(slots, key=lambda k: -values[k]), key=lambda k: values[k]):
        tied = list(tied)
        total = sum(slots[k] for k in tied)
        kept = (effective(position + total) - effective(position)) / total
        result.update(dict.fromkeys(tied, kept))
        position += total
    return result


class _Scaled(dict):
    """Unit values with crowded kinds scaled down, memoized per read."""
    def __init__(self, values, kept):
        super().__init__()
        self.values, self.kept = values, kept

    def __missing__(self, name):
        value = self[name] = self.values[name] * self.kept.get(name, 1.)
        return value


def card_power(env, card, sacrifice=0):
    """Card power with crowded unit values; call inside a scoring scope."""
    context = context_for(env)
    if not hasattr(context, 'crowd_kept'):
        context.crowd_kept = factors(env, context.unit_values, context.crowd_kinds)
        if context.crowd_kept:
            context.unit_values = _Scaled(context.unit_values, context.crowd_kept)
            context.cards = {}  # card statistics hold the value table they were built with
    return undiscounted_card_power(env, card, sacrifice)
