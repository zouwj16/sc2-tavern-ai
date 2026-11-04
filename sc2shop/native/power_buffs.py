"""Battlefield-dependent upgrade coefficients, using map gold semantics."""
from .scoring import ADDON_SYNERGY_UPGRADE, context_for
from .range_buffs import UPGRADES as RANGE_UPGRADES


def golden_count(env):
    # The map checks a live card and gf_卡牌具有三连效果, not its gold artwork.
    # Eggs (template -1) and miners qualify; identity 8 pseudo-gold does not.
    return context_for(env).golden_count()


def golden_bonus(env, card):
    count = context_for(env).card(card).upgrade_counts.get(6, 0) if 6 in env.attribute_upgrades else 0
    return .1 * (1 + golden_count(env)) * count if count else 0.


def attribute_multiplier(env, card, sacrifice=0):
    stats = context_for(env).card(card)
    kerrigan = stats.has_kerrigan
    crystal = 0.
    gravity = .05 if 34 in env.attribute_upgrades and stats.upgrade_counts.get(34) else 0.
    if 18 in env.attribute_upgrades and stats.upgrade_counts.get(18):
        from .void_crystal import bonus
        base=stats.base(sacrifice)
        crystal=bonus(stats,sacrifice)/base if base else 0.
    if stats.flat_buff_coefficients:
        from .buff_rewards import adjustment
        base=stats.base(sacrifice)
        crystal+=adjustment(stats,sacrifice)/base if base else 0.
    if env.state.hero == '攻城坦克':
        from .hero24_rewards import TANK_REPLACED, tank_flat_bonus
        ordinary = sum(u not in (6, ADDON_SYNERGY_UPGRADE, 18, 31, 34) and u not in RANGE_UPGRADES
                       and u not in TANK_REPLACED and u in env.attribute_upgrades
                       and not (u == 1 and kerrigan) for u in card.upgrades)
        return 1. + .1 * ordinary + golden_bonus(env, card) + tank_flat_bonus(env, card) + crystal + gravity
    ordinary = sum(u not in (6, ADDON_SYNERGY_UPGRADE, 18, 28, 31, 34) and u not in RANGE_UPGRADES
                   and u in env.attribute_upgrades and not (u == 1 and kerrigan)
                   for u in card.upgrades)
    sunshine = 0.
    if stats.upgrade_counts.get(28):
        from .sunshine import layers
        paired, independent = layers(stats)
        # Preserve this legacy formula's existing pair total (.1 Potential +
        # .1 Sunshine); the maintained v7 path separately keeps its .25 pair.
        sunshine = .1*paired + (independent*stats.sunshine_coefficient if independent else 0.)
    return 1. + .1 * ordinary + golden_bonus(env, card) + sunshine + crystal + gravity
