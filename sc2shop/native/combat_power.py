"""The two public combat metrics; reward scoring remains independent."""
from .observation_base_power import card_base_power, observation_base_power

PROTOCOL = 'raw-with-sacrifice-and-final-neutral-v2'


def raw_power(env):
    from sc2shop.rl.evaluation_metrics import raw_power_with_sacrifice
    return raw_power_with_sacrifice(env)


def final_power(env):
    return env.power(unit_values=env.public_unit_values)


def final_card_power(env, card, sacrifice=0):
    from .scoring import scoring_scope
    if card is None:
        return 0.
    with scoring_scope(env, unit_values=env.public_unit_values):
        return env.card_power(card, sacrifice)
