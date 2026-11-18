"""Explicit economic power proxy; additive buffs, no simulated combat."""
from ..native.mechanics import aura, golden
from ..native.hero24_rewards import TANK_REPLACED, tank_flat_bonus
from ..native.kerrigan_power import scoring_base
from ..native.power_buffs import golden_bonus
from ..native.scoring import ADDON_SYNERGY_UPGRADE, context_for
from ..native.range_buffs import UPGRADES as RANGE_UPGRADES


# The map triple reward draws upgrade definitions 4 through 9.
# These combat buffs stay attached through transfers and fusion; gold
# appearance itself contributes no direct power coefficient.
TRIPLE_BUFF_UPGRADES = frozenset((4, 5, 7, 8, 9))
VOID_ENERGY_UPGRADE = 37


# Unit auras follow the units when transferred to another battlefield card.
# RaynorCommando is the sniper, not the commander that supplies the aura.
UNIT_AURA_COEFFICIENTS = {'Raynor01': .08, 'HotSLeviathan': .08, 'ArbiterMP': .15}


def battlefield_aura_bonus(env):
    score = context_for(env)
    context = score.cache
    if context is not None and 'aura' in context:
        return context['aura']
    present = {unit.type for card in env.state.board[1:] if card is not None
               for unit in score.card(card).real_units if unit.type in UNIT_AURA_COEFFICIENTS}
    if env.state.hero in ('干扰者', '王虫'):
        present.update(unit.type for unit in env.state.temporary_units
                       if not unit.phantom and unit.type in UNIT_AURA_COEFFICIENTS)
    # Fixed iteration order also makes this deterministic across worker processes.
    result = sum(value for unit, value in UNIT_AURA_COEFFICIENTS.items() if unit in present)

    if context is not None: context['aura'] = result
    return result

def projection_ratio(env, card):
    if not card.unit_type3:
        return 0.
    source = aura(env, (77,))
    extra = (.30 if golden(env.state.board[source]) else .15) if source else 0.
    return max(0., .05 + .10 * card.custom6 + extra)


def base_power(env, card, sacrifice=0):
    from ..native.observation_base_power import card_base_power
    return card_base_power(env.rules, card)


def shield_charge_bonus(env, card):
    # Included once in native.shield_melee, jointly with Zeratul shields.
    return 0.


FIXED_UPGRADE_COEFFICIENTS = {10: .15, 16: .15, 17: .125, 20: .15, 21: .15, 34: .05, 39: .15}


def selected_upgrade_bonus(env, card):
    stats = context_for(env).card(card)
    counts = stats.upgrade_counts
    result = 0.
    for upgrade, coefficient in FIXED_UPGRADE_COEFFICIENTS.items():
        if upgrade not in env.attribute_upgrades:
            continue
        count = counts.get(upgrade, 0)
        if not count:  # adds exactly 0.
            continue
        if env.rules.upgrades[str(upgrade)]['lv_不可叠加']:
            count = min(1, count)
        if upgrade == 20:
            result += .15 + .05 * (count - 1)
        else:
            result += coefficient * count
    if env.state.hero == '攻城坦克':
        synergy = .1 if all(i in card.upgrades and i in env.attribute_upgrades for i in (4, 31)) else 0.
        return result + tank_flat_bonus(env, card) + synergy
    if counts.get(28):
        from ..native.sunshine import bonus
        result += bonus(stats)
    synergy = .1 if all(i in card.upgrades and i in env.attribute_upgrades for i in (4, 31)) else 0.
    return result + synergy


def nano_hormone_discount(env, card, sacrifice=0):
    # Definition 10: biological units keep +15%; all others receive +7.5%.
    # Do not discount the other upgrades, auras or the biological part of a mixed card.
    if 10 not in env.attribute_upgrades:
        return 0.
    stats = context_for(env).card(card)
    count = stats.upgrade_counts.get(10, 0)
    if not count:
        return 0.
    if env.rules.upgrades['10']['lv_不可叠加']:
        count = min(1, count)
    return .075 * count * stats.nonbiological_base(sacrifice)


def card_power(env, card, sacrifice=0):
    # Upgrade definition 27 is Inner Potential; 28 is Sunshine.
    context = context_for(env)
    stats = context.card(card)
    kerrigan = stats.has_kerrigan
    sunshine = 28 in card.upgrades
    tank = env.state.hero == '攻城坦克'
    ordinary = sum(not (tank and upgrade in TANK_REPLACED) and not (upgrade == 1 and kerrigan) and upgrade in env.attribute_upgrades and upgrade not in TRIPLE_BUFF_UPGRADES
                   and upgrade not in (6, ADDON_SYNERGY_UPGRADE, VOID_ENERGY_UPGRADE, 18, 19, 27, 28, 31) and upgrade not in RANGE_UPGRADES and upgrade not in FIXED_UPGRADE_COEFFICIENTS
                   and (upgrade != 27 or sunshine) for upgrade in card.upgrades)
    triple = sum(upgrade in env.attribute_upgrades and upgrade in TRIPLE_BUFF_UPGRADES
                 and upgrade not in RANGE_UPGRADES
                 for upgrade in card.upgrades)
    battlefield = battlefield_aura_bonus(env) if env.power_auras_v8 else 0.
    projection = projection_ratio(env, card)
    # Definition 37 is non-stacking and follows current projection,
    # including layer changes and the current unique construct aura.
    void_energy = .5 * projection if VOID_ENERGY_UPGRADE in card.upgrades else 0.
    addon = context.addon_bonus(card)
    crystal = 0.
    if stats.upgrade_counts.get(18) and 18 in env.attribute_upgrades:
        from ..native.void_crystal import bonus as crystal_bonus
        crystal = crystal_bonus(stats,sacrifice)
    if stats.flat_buff_coefficients:
        from ..native.buff_rewards import adjustment
        crystal += adjustment(stats,sacrifice)
    return scoring_base(env, card, sacrifice) * (
        1. + .1 * ordinary + .2 * triple + golden_bonus(env, card) + .5 * projection + void_energy + battlefield + addon + selected_upgrade_bonus(env, card)) - nano_hormone_discount(env, card, sacrifice) + shield_charge_bonus(env, card) + crystal
