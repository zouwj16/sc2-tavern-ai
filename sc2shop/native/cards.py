"""Handwritten card economy functions; no source or effect-text execution."""
from .events import Event, EventKind
from .mechanics import (adjacent, award, change_units, gain_dark, golden, hatch,
                        live_slots, mass_cycles, powered, psionic_active, spawn, warp, change_family)
from .upgrades import add


def roach_squad(env, slot, event):
    if event.kind is EventKind.SELF_SELL_POST:
        spawn(env, (('Roach', 4 if golden(event.card) else 2),), origin=slot)


def hatching_roach(env, slot, event):
    if event.kind in (EventKind.ROUND_END, EventKind.SELF_SELL_PRE):
        card = event.card if event.kind is EventKind.SELF_SELL_PRE else env.state.board[slot]
        count = (2 if event.kind is EventKind.SELF_SELL_PRE else 1) * (2 if golden(card) else 1)
        hatch(env, slot, (('Roach', count),))


def refugee_camp(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.SPAWN_ANY:
        award(env, (slot,), (('Marine', 2 if golden(card) else 1),))
    elif event.kind is EventKind.ROUND_END and len(live_slots(env, 1)) >= 5:
        spawn(env, (('InfestedTerranCampaign', 2 if golden(card) else 1),), origin=slot)


def buried_hydralisk(env, slot, event):
    if event.kind is EventKind.SELF_SELL_POST:
        spawn(env, (('Hydralisk', 6 if golden(event.card) else 3),), origin=slot)


def ferocious_beast(env, slot, event):
    if event.kind is EventKind.SELF_SELL_POST:
        spawn(env, (('Ultralisk2', 2 if golden(event.card) else 1),), origin=slot)


def solar_bombardment(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.ROUND_END:
        hatch(env, slot, (('Ravager', 2 if golden(card) else 1),))
    elif event.kind is EventKind.TAVERN_UPGRADE:
        award(env, (slot,), (('Ravager', 2 if golden(card) else 1),))


def underground_ambush(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.SELF_ENTER:
        hatch(env, slot, (('LurkerMP', 2 if golden(card) else 1),))
    elif event.kind is EventKind.ROUND_END and len(live_slots(env, 1)) >= 6:
        award(env, (slot,), (('LurkerMP', 4 if golden(card) else 2),))


def brood_lords(env, slot, event):
    card = event.card if event.kind is EventKind.SELF_SELL_POST else env.state.board[slot]
    count = 2 if golden(card) else 1
    if event.kind is EventKind.SELF_SELL_POST:
        spawn(env, (('BroodLord', 2 * count),), origin=slot)
    elif event.kind is EventKind.ROUND_END:
        for original in ('Mutalisk', 'PrimalFlyer', 'Corruptor'):
            change_family(env, slot, original, 'BroodLord', count)


def leviathan(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.SELF_ENTER:
        award(env, live_slots(env, 1), (('Corruptor', 4 if golden(card) else 2),))
    elif event.kind is EventKind.ROUND_END:
        award(env, adjacent(env, slot, 1), (('PrimalFlyer', 4 if golden(card) else 2),))


def power_station(env, slot, event):
    if event.kind is EventKind.ENTER_POST:
        for _ in range(2 if golden(env.state.board[slot]) else 1):
            targets = [i for i in live_slots(env) if any(u.type == 'Pylon' for u in env.state.board[i].units)]
            if targets:
                target = targets[env.rng.randint(1, len(targets)) - 1]
                change_units(env, target, 'Pylon', 'VoidPylon')


def wild_crystal(env, slot, event):
    if event.kind is EventKind.SELF_SELL_PRE:
        env._receive_card(160)
        if golden(event.card):
            env._receive_card(160)


def zealot_storm(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.ROUND_END:
        for _ in mass_cycles(env, slot, 3):
            award(env, (slot,), (('Zealot', 4 if golden(card) else 2),))


def shadow_guard(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.SELF_ENTER:
        add(env, slot, 3)
    elif event.kind is EventKind.VOID_PYLON_ANY:
        # Aura selects the first holder, with golden priority.
        from .mechanics import aura
        if aura(env, (51,)) == slot:
            award(env, (event.subject,), (('DarkTemplarShakuras', int(3 * (1.7 if golden(card) else 1))),))


def warp_deployment(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.ROUND_END:
        warp(env, (('Zealot', 1), ('Stalker', 2)), repetitions=2 if golden(card) else 1)
        for _ in mass_cycles(env, slot, 4):
            warp(env, (('AdeptElite', 2 if golden(card) else 1),))


def warp_offensive(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.WARP_ANY:
        award(env, (slot,), (('Stalker', 2 if golden(card) else 1),))
    elif event.kind is EventKind.ROUND_END:
        for _ in mass_cycles(env, slot, 4):
            award(env, (slot,), (('StalkerPurifier', 2 if golden(card) else 1),))


def unstoppable(env, slot, event):
    card = env.state.board[slot]
    count = 2 if golden(card) else 1
    if event.kind is EventKind.SELF_ENTER:
        warp(env, (('Archon2', count),))
    elif event.kind is EventKind.ROUND_END:
        for _ in mass_cycles(env, slot, 5):
            warp(env, (('Archon2', count),))
        if psionic_active(env, slot):
            warp(env, (('Archon2', count),))


def karax(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.ROUND_END:
        count = 2 if golden(card) else 1
        award(env, (slot,), (('SentryPurifier', count),))
        warp(env, (('Reaver', count),))
        if len(live_slots(env, 2)) >= 6:
            award(env, (slot,), (('Colossus2', count),))


def golden_armada(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.ROUND_END:
        count = 2 if golden(card) else 1
        for _ in mass_cycles(env, slot, 5):
            award(env, (slot,), (('Scout', count),))
        for _ in mass_cycles(env, slot, 7):
            award(env, (slot,), (('Tempest2', count),))


def void_armada(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.ROUND_END:
        count = 2 if golden(card) else 1
        award(env, (slot,), (('Pylon', count),))
        for _ in mass_cycles(env, slot, 7):
            warp(env, (('VoidRay', count), ('Phoenix', count)))


def aldaris(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.ROUND_END and len(live_slots(env, 2)) >= 5:
        award(env, (slot,), (('ImmortalAiur', 2 if golden(card) else 1),))


def small_profit(env, slot, event):
    if event.kind is EventKind.SELF_SELL_PRE:
        env.change_refreshes(2 if golden(event.card) else 1)


def taurens(env, slot, event):
    if event.kind is EventKind.ROUND_END:
        award(env, adjacent(env, slot), (('TaurenSpaceMarine', 2 if golden(env.state.board[slot]) else 1),))


def swann_fleet(env, slot, event):
    if event.kind is EventKind.ROUND_END:
        award(env, adjacent(env, slot), (('FactoryFlying', 4 if golden(env.state.board[slot]) else 2),))


def tavern_logistics(env, slot, event):
    if event.kind is EventKind.ROUND_END and not live_slots(env, 0):
        award(env, (slot,), (('MengskThor2', 2 if golden(env.state.board[slot]) else 1),))


def immortal_squad(env, slot, event):
    if event.kind is EventKind.DARK_SELF:
        award(env, (slot,), (('PrisonZealot', 2 if golden(env.state.board[slot]) else 1),))


def blood_hunter(env, slot, event):
    card = env.state.board[slot]
    count = 2 if golden(card) else 1
    if event.kind is EventKind.DARK_SELF:
        award(env, (slot,), (('DarkTemplarTaldarim', count),))
    elif event.kind is EventKind.ROUND_END and card.custom2 >= 8:
        award(env, (slot,), (('ImmortalTaldarim', count),))


def death_fleet(env, slot, event):
    if event.kind is EventKind.DARK_SELF:
        award(env, (slot,), (('VoidRayTaldarim', 2 if golden(env.state.board[slot]) else 1),))


def unfettered_zeal(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.SELF_ENTER:
        add(env, slot, 2)
    elif event.kind is EventKind.ROUND_END:
        for _ in mass_cycles(env, slot, 5):
            award(env, (slot,), (('ZealotAiur', 6 if golden(card) else 3),))


def static_card(env, slot, event):
    """Templates with an empty effect string have no card-local economy effect.

    Shared entry, sale, triple and upgrade operations still apply to them.
    """


def hatchery_sale(env, slot, event):
    from .map_ai13 import hatchery_sale as apply
    apply(env, slot, event)

HANDWRITTEN = {24:roach_squad, 25:hatching_roach, 26:refugee_camp, 27:buried_hydralisk,
               30:ferocious_beast, 32:solar_bombardment, 33:underground_ambush,
               34:hatchery_sale, 39:brood_lords, 42:leviathan, 44:static_card,
               45:power_station, 46:wild_crystal, 49:zealot_storm, 51:shadow_guard,
               52:warp_deployment, 55:warp_offensive, 56:unstoppable, 58:karax,
               62:golden_armada, 63:void_armada, 65:aldaris, 68:small_profit,
               87:static_card, 88:static_card, 90:taurens, 91:swann_fleet,
               93:tavern_logistics, 95:immortal_squad, 96:blood_hunter, 100:death_fleet,
               121:unfettered_zeal, 138:static_card, 139:static_card, 141:static_card,
               142:static_card, 144:static_card, 145:static_card, 147:static_card,
               148:static_card, 149:static_card, 150:static_card, 152:static_card,
               161:static_card, 164:static_card, 165:static_card, 166:static_card,
               167:static_card, 168:static_card, 172:static_card,
               173:static_card, 174:static_card, 175:static_card,
               156:static_card, 157:static_card, 160:static_card,
               176:static_card, 177:static_card, 178:static_card}
