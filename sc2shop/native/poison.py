"""Poison's fixed reward estimate scales with damage, never attack speed.

Keep this outside ordinary/hero buff multiplication so damage is applied once.
Only poison-bearing cards build coefficients, once per real unit type.
"""
PROTOCOL = 'poison-damage-scaled-v1'
DAMAGE = {12: .4, 17: .25, 21: .3, 27: .5, 33: .2, 40: .25}


def bonus(stats, sacrifice=0):
    env, card, counts = stats.env, stats.card, stats.upgrade_counts
    if not counts.get(31) or 31 not in env.attribute_upgrades:
        return 0.
    from .buff_rewards import weighted
    default, overrides = stats.buff_coefficients['31']
    # Reward overrides do not remove an attached upgrade's physical damage.
    nonstacking = env.rules.nonstacking_upgrades
    damage = 1. + sum(value * (min(1, counts.get(u, 0)) if u in nonstacking else counts.get(u, 0))
                      for u, value in DAMAGE.items())
    damage += .02 * min(max(card.custom2, 0), 8)
    if counts.get(6):
        from .scoring import context_for
        damage += .1 * (1 + context_for(env).golden_count()) * counts[6]
    if counts.get(37):
        from sc2shop.rl.power_scoring import projection_ratio
        damage += projection_ratio(env, card)
    tactical = .2 if counts.get(7) else 0.
    spine = .1 * counts.get(22, 0) if env.state.hero != '攻城坦克' else 0.
    forge = .005 * env.state.hero_state['forge_points'] if env.state.hero == '锻炉' else 0.
    # Preserve the existing hero durability/time estimates; Forge damage is
    # included below, not multiplied into poison a second time by hero_combat.
    hero = 1.2 if env.state.hero in ('蟑螂', '护盾电池') else 1.15 if env.state.hero == '狂热者' else 1.
    if not (tactical or spine or forge or overrides):
        return weighted(stats, default * damage * hero, overrides, sacrifice)
    filters = env.rules.unit_filters
    coefficients = {}
    for kind in stats.unit_counts:
        if kind is None:
            continue
        multiplier = damage
        if not filters.ranged[kind]:
            multiplier += tactical
        elif filters.biological[kind]:
            multiplier -= spine
        if forge and filters.effective_ground(kind, lifted=stats.lifted):
            multiplier += forge
        coefficients[kind] = overrides.get(kind, default) * max(0., multiplier) * hero
    return weighted(stats, 0., coefficients, sacrifice)
