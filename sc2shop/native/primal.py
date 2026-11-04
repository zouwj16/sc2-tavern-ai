"""Explicit Primal Zerg economy callbacks."""
from .events import EventKind
from .mechanics import adjacent, aura, award, golden, live_slots
from .production import exchange, remove_unit


def gather(env, slot, card, kind, ratio):
    targets = adjacent(env, slot, left=False)
    if targets:
        target = targets[0]
        count = sum(u.type == 'MatriarchDNAPickup' and not u.phantom for u in card.units)
        award(env, (target,), ((kind, count // ratio),))
        if env.state.board[target].subtype == 2:
            award(env, (target,), (('MatriarchDNAPickup', count),))


def primal_roach(env, slot, event):
    if event.kind is EventKind.SELF_SELL_PRE:
        gather(env, slot, event.card, 'PrimalRoach', 1)


def primal_hydralisk(env, slot, event):
    if event.kind is EventKind.SELF_SELL_PRE:
        gather(env, slot, event.card, 'PrimalHydralisk', 1)
    elif event.kind is EventKind.ROUND_END:
        count = 2 if golden(env.state.board[slot]) else 1
        award(env, (slot,), (('PrimalHydralisk', count), ('MatriarchDNAPickup', 2 * count)))


def primal_mutalisk(env, slot, event):
    if event.kind is EventKind.ENTER_PRE:
        award(env, adjacent(env, slot, left=False), (('MatriarchDNAPickup', 2 if golden(env.state.board[slot]) else 1),))
    elif event.kind is EventKind.ROUND_END and env.state.player['gv_玩家的晶体矿数'] >= 1:
        total = 0
        for target in live_slots(env):
            count = sum(u.type == 'MatriarchDNAPickup' and not u.phantom for u in env.state.board[target].units)
            total += count
            remove_unit(env, target, 'MatriarchDNAPickup', count)
        award(env, (slot,), (('PrimalMutalisk', total // 2),))


def ravasaur(env, slot, event):
    if event.kind is EventKind.SELF_SELL_PRE:
        gather(env, slot, event.card, 'Ravasaur', 2)
    elif event.kind is EventKind.ROUND_END:
        count = 2 if golden(env.state.board[slot]) else 1
        award(env, (slot,), (('Ravasaur', count), ('MatriarchDNAPickup', 3 * count)))


def primal_ultralisk(env, slot, event):
    if event.kind is EventKind.SELF_SELL_PRE:
        gather(env, slot, event.card, 'HotSTorrasque2', 4)
    elif event.kind is EventKind.ROUND_END:
        count = 2 if golden(env.state.board[slot]) else 1
        award(env, (slot,), (('PrimalUltralisk', count),))
        neutral = len(live_slots(env, 3)) + len(live_slots(env, 4))
        award(env, (slot,), (('MatriarchDNAPickup', neutral * count),))


def primal_igniter(env, slot, event):
    if event.kind is EventKind.ROUND_END:
        card = env.state.board[slot]
        essence = sum(u.type == 'MatriarchDNAPickup' and not u.phantom for u in card.units)
        existing = sum(u.type == 'RoachVile' and not u.phantom for u in card.units)
        count = max(0, min(32 if golden(card) else 16, essence * 2) - existing)
        award(env, (slot,), (('RoachVile', count),))


def kerris(env, slot, event):
    if event.kind is EventKind.ROUND_END:
        exchange(env, slot, 'MatriarchDNAPickup', 'MitosaurusB2', 2)
    elif event.kind is EventKind.SELL_PRE:
        if any(env.rules.unit_filters.heroic[u.type] and not env.rules.economy['units'][u.type]['user1']
               and not u.phantom for u in event.card.units):
            award(env, (slot,), (('MatriarchDNAPickup', 6 if golden(env.state.board[slot]) else 3),))


def dehaka(env, slot, event):
    if event.kind is EventKind.ROUND_END and aura(env, (108,)) == slot and env.state.player['gv_玩家的晶体矿数'] >= 1:
        from .rewards import schedule
        schedule(env, '开始', 'dehaka_discover', origin=slot)
        award(env, (slot,), (('DehakaReviveCocoon', 1),))
    elif event.kind is EventKind.ROUND_START:
        remove_unit(env, slot, 'DehakaReviveCocoon', -1)
    elif event.kind is EventKind.SELL_PRE:
        count = sum(u.type == 'MatriarchDNAPickup' and not u.phantom for u in event.card.units)
        if count >= 3:
            award(env, (slot,), (('DehakaMirrorImage', 4 if golden(env.state.board[slot]) else 2),))


HANDWRITTEN = {101: primal_roach, 102: primal_hydralisk, 103: primal_mutalisk,
               104: ravasaur, 105: primal_ultralisk, 106: primal_igniter,
               107: kerris, 108: dehaka}
