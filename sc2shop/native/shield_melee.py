"""Logarithmic shields and a ground-only-attacker/gravity reward proxy."""
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

from .hero24_rewards import metadata as combat_metadata
from .kerrigan_power import FORMS, unit_power
from .scoring import context_for


GROUND_ONLY_EXEMPT = frozenset((
    'Queen', 'Infestor',
    'VikingFighter', 'VikingAssault',
    'HelsAngelFighter', 'HelsAngelAssault',
    'MengskVikingFighter', 'MengskVikingAssault',
))
GROUND_DISCOUNT_ADDITIONAL = frozenset((
    'Liberator', 'LiberatorAG', 'Battlecruiser', 'Battlecruiser2',
))


@lru_cache(maxsize=1)
def metadata():
    path = Path(__file__).parent/'data/shield-melee.json'
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != path.with_suffix('.sha256').read_text().strip():
        raise ValueError('Shield/melee metadata fingerprint mismatch')
    return json.loads(raw)['units']


@lru_cache(maxsize=1)
def ground_only_types():
    """Units subject to the ground discount, independent of gravity support."""
    def ground(filters):
        require,exclude=filters.split(';')
        return 'Air' not in require.split(',') and 'Ground' not in exclude.split(',')
    return GROUND_DISCOUNT_ADDITIONAL | frozenset(kind for kind,row in metadata().items()
        if not row['anti_air'] and any(ground(value) for value in row['weapons'].values())
        and kind not in GROUND_ONLY_EXEMPT and row['battle'] not in GROUND_ONLY_EXEMPT
        and 'Liberator' not in kind and 'Liberator' not in row['battle'])


def scene(env):
    # Composition uses original mineral + gas values. Reward overrides and
    # race coefficients must not change support or ground-only fractions.
    data, values = metadata(), env.rules.economic_unit_values
    excluded = {'Pylon','VoidPylon','Reactor','TechLab','TechReactor'}
    reflect_gravity = False
    only_ground=ground_only_types()
    total = ground_value = support = 0.
    for card in env.state.board[1:]:
        if card is None: continue
        gravity = 34 in card.upgrades
        reflect_gravity |= gravity and 4 in card.upgrades
        for unit in card.units:
            if unit.phantom or unit.type is None or unit.type in excluded: continue
            kind = unit.type; value = values[kind]; info = data[kind]
            total += value
            if kind in only_ground: ground_value += value
            if gravity and info['anti_air']: support += value
    p = ground_value/total if total else 0.
    g = 1. if reflect_gravity else min(1., support/(.3*total)) if total else 0.
    return dict(ground_only=ground_value, total=total, support=support, fraction=p,
                gravity=g, coefficient=1.-.3*p*(1.-g), reflect_gravity=reflect_gravity)


class DiscountValues(dict):
    """Memoized per read: each kind is computed once by the same expression."""
    def __init__(self, values, coefficient):
        super().__init__()
        self.values, self.coefficient, self.ground_only = values, coefficient, ground_only_types()
    def __missing__(self, kind):
        value = self[kind] = self.values[kind]*(self.coefficient if kind in self.ground_only else 1.)
        return value


def shield_bonus(env, card):
    context = context_for(env)
    cover = context.zeratul_coverage()
    if not cover and 19 not in card.upgrades: return 0.
    stats = context.card(card)
    if not stats.slot: return 0.
    energy = stats.energy_strength if 19 in card.upgrades else 0.
    if not cover and not energy: return 0.
    data, result = combat_metadata(), 0.
    for unit in context.card(card).real_units:
        kind = unit.type
        stats = env.rules.economy['units'][kind]
        life = stats['life_max']; value = context.unit_values[kind]
        if kind in FORMS:
            life += context.card(card).sacrifice_health
            value = unit_power(env,kind,life,unit_values=context.unit_values,card=card)
        extra = 100.*cover*data[kind]['zeratul_shield_target']
        if not env.rules.units[kind]['attributes']['Structure']: extra += 5.*energy
        durability = life+stats['shields_max']
        if extra and durability > 0:
            result += .5*value*math.log1p(extra/durability)
    return result
