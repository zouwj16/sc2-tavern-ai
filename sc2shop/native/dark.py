"""Dark-container and Void-projection card rules."""
from .events import EventKind, grant_units
from .mechanics import (DARK_CONTAINERS, PSIONIC, adjacent, award, gain_shadow,
                        golden, live_slots, project, psionic_active, remove_card, take_cards, dark_container, psionic)
from .zerg import random_elite


def annihilation(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.DARK_SELF:
        award(env, (slot,), (('TaldarimStalker', 2 if golden(card) else 1),))
    elif event.kind is EventKind.ROUND_END:
        neighbors = adjacent(env, slot)
        # Despite the source condition's name, it compares template indices.
        if len(neighbors) == 2 and env.state.board[neighbors[0]].template_id == env.state.board[neighbors[1]].template_id:
            left, right = neighbors
            for index, unit in enumerate(tuple(card.units), 1):
                grant_units(env, right if index % 2 else left, unit.type, 1)
            remove_card(env, slot)


def destroyer(env, slot, event):
    if event.kind is EventKind.SELF_SELL_PRE:
        award(env, adjacent(env, slot, right=False),
              (('VoidRayTaldarim', min(int(event.card.custom2), 30 if golden(event.card) else 10)),))


def punishment_walker(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.SELF_ENTER:
        stolen = 0
        for target in live_slots(env):
            other = env.state.board[target]
            if dark_container(other) and other.tier <= 4:
                stolen += other.custom2
                other.custom2 = 0
        card.custom2 += stolen
        award(env, (slot,), (('ColossusTaldarim2', stolen // 5),))
        p = env.state.player
        p['gv_玩家已选择的卡牌'] = p['gv_玩家已选择的陈列商品'] = 0
    elif event.kind is EventKind.ROUND_END:
        if card.custom2 >= 8:
            award(env, (slot,), (('ColossusTaldarim2', 2 if golden(card) else 1),))
        if card.custom2 >= 16:
            card.custom2 -= 8
            award(env, (slot,), (('ColossusTaldarim2', 2 if golden(card) else 1),))


def void_army(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.ROUND_END:
        count = 2 if golden(card) else 1
        if psionic_active(env, slot):
            award(env, (slot,), (('HybridDestroyer', count),))
        for race, kind in ((0, 'Goliath'), (2, 'Dragoon'), (1, 'RoachCorpser')):
            if live_slots(env, race) or live_slots(env, 4):
                award(env, (slot,), ((kind, count),))


def adaptable(env, slot, event):
    if event.kind is EventKind.ROUND_END:
        variants = {row['lv_原类型'] for row in env.rules.static_arrays['gv_精英单位类型']['values'].values()}
        for _ in range(10 if golden(env.state.board[slot]) else 6):
            targets = [i for i in live_slots(env) if any(not u.phantom and u.type in variants
                       and env.rules.unit_filters.biological[u.type] for u in env.state.board[i].units)]
            if targets:
                random_elite(env, targets[env.rng.randint(1, len(targets)) - 1], 'Biological')


def dark_omen(env, slot, event):
    if event.kind is EventKind.ROUND_END:
        card = env.state.board[slot]
        count = card.custom6 if card.unit_type3 else 0
        award(env, (slot,), (('HybridDestroyer', count * (2 if golden(card) else 1)),))


def malash(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.ROUND_END:
        for target in adjacent(env, slot):
            if env.state.board[target].unit_type3:
                for _ in range(2 if golden(card) else 1):
                    gain_shadow(env, target)
    if event.kind in (EventKind.SELF_ENTER, EventKind.ROUND_END):
        for target in adjacent(env, slot):
            project(env, target)
        if event.kind is EventKind.ROUND_END and psionic_active(env, slot):
            award(env, (slot,), (('HighTemplarTaldarim', 2 if golden(card) else 1),))


def alarak(env, slot, event):
    if event.kind is EventKind.SELF_ENTER:
        candidates = [i for i in live_slots(env) if i != slot]
        targets = []
        for _ in range(2):
            if candidates:
                selected = candidates[env.rng.randint(1, len(candidates)) - 1]
                targets.append(selected)
                candidates.remove(selected)
        take_cards(env, slot, targets)


def void_construct(env, slot, event):
    if event.kind is EventKind.ROUND_END and psionic_active(env, slot):
        from .production import elite
        for target in live_slots(env):
            if psionic(env.state.board[target]):
                elite(env, (target,), 'Allunits', -1)


def soy_milk(env, slot, event):
    if event.kind is EventKind.SELF_ENTER:
        for target in live_slots(env):
            project(env, target)
            env.state.board[target].custom6 = 3


def unclean_preaching(env, slot, event):
    if event.kind is EventKind.SELF_ENTER:
        for target in adjacent(env, slot, right=False):
            project(env, target)
    elif event.kind is EventKind.ROUND_START:
        targets = [i for i in live_slots(env) if env.state.board[i].unit_type3]
        award(env, targets, (('HybridNemesis', 2 if golden(env.state.board[slot]) else 1),))


HANDWRITTEN = {69: void_army, 71: adaptable, 73: dark_omen, 74: malash,
               75: alarak, 77: void_construct, 79: soy_milk,
               97: annihilation, 98: destroyer, 99: punishment_walker, 120: unclean_preaching}
