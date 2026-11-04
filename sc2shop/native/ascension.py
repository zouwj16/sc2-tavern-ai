"""Ascension's direct additive power; poison and sunshine own indirect effects."""
from .buff_rewards import weighted
from .shield_melee import metadata


def bonus(stats, sacrifice=0):
    dark = min(max(stats.card.custom2, 0), 8)
    if not dark:
        return 0.
    rules = stats.env.rules
    combat = metadata()
    coefficients = {}
    for kind in stats.unit_counts:
        if kind is None:
            continue
        ranged = rules.unit_filters.ranged[kind]
        data = rules.economy['units'][kind]
        # Damage and combined life/shields each carry half weight. Shields are
        # not a third percentage bonus; unarmed support gets durability only.
        coefficients[kind] = .01 * dark * (int(ranged or combat[kind]['melee'])
            + int(bool(data['life_max'] or data['shields_max']))) + (.1 if dark == 8 and ranged else 0.)
    return weighted(stats, 0., coefficients, sacrifice)
