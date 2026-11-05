"""User-selected health proxy for the two Kerrigan forms (not combat simulation)."""
FORMS = frozenset(('KerriganGhostLab', 'KerriganChar'))
from .scoring import context_for


def health_power(health, queen=False, queen_bonus=15000., soft_cap=0., excess_coefficient=1.):
    health = max(0., float(health))
    if not queen:
        return min(health, 5000.) + 0.5 * max(health - 5000., 0.)
    if soft_cap>0:
        health = min(health, soft_cap) + max(health-soft_cap, 0.)*excess_coefficient
    return 1.5 * min(health, 5000.) + max(health - 5000., 0.) + queen_bonus


def present(card):
    return any(not u.phantom and u.type in FORMS for u in card.units)


def sacrifice_health(env, card):
    return context_for(env).card(card).sacrifice_health


def unit_power(env, unit_type, health, *, unit_values=None, card=None):
    # Use the same race factor as the underlying unit, including the fixed bonus.
    if unit_values is None:
        unit_values = context_for(env).unit_values
    factor = unit_values[unit_type] / env.rules.unit_value(unit_type)
    context = context_for(env)
    bonus = context.queen_bonus_for(card) if card is not None else context.queen_bonus
    return health_power(health, unit_type == 'KerriganChar', bonus, context.kerrigan_health_soft_cap, context.kerrigan_health_excess_coefficient) * factor


def scoring_base(env, card, sacrifice=0):
    return context_for(env).card(card).base(sacrifice)
