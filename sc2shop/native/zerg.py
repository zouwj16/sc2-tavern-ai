"""Explicit Zerg card economy callbacks."""
from .events import EventKind, grant_units
from .mechanics import (adjacent, aura, award, change_units, change_family, golden, hatch,
                        live_slots, psionic_active, spawn, take_cards, hatch_bulk, spawn_callback, has_role)
from .production import elite, remove_unit


def random_elite(env, slot, required=None, excluded=None):
    variants = {row['lv_原类型']: row['lv_精英变种']
                for row in env.rules.static_arrays['gv_精英单位类型']['values'].values()}
    kinds = [u.type for u in env.state.board[slot].units
             if not u.phantom and u.type in variants
             and (required is None or (env.rules.generated['movers'][u.type] != 'Ground' if required == 'Flying'
                                      else env.rules.units[u.type]['attributes'][required]))
             and (excluded is None or not env.rules.units[u.type]['attributes'][excluded])]
    if kinds:
        kind = kinds[env.rng.randint(1, len(kinds)) - 1]
        change_units(env, slot, kind, variants[kind], phantoms=False)


def explosive_nest(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.ROUND_END:
        if len(card.units) >= 20:
            hatch_bulk(env, slot, 'BanelingElite' if golden(card) else 'Baneling', 2, extra_zagara=True)
        if golden(card):
            from .mechanics import change_family
            change_family(env, slot, 'Zergling', 'Baneling')
    elif event.kind is EventKind.SELL_PRE and aura(env, (28,)) == slot:
        # The map targets the leftmost holder of this aura, including fused
        # cards. The golden-priority listener is not necessarily the receiver.
        first = next(i for i in live_slots(env) if has_role(env.state.board[i], (28,)))
        for unit in tuple(event.card.units):
            if unit.type in ('Zergling', 'HotSSwarmling'):
                grant_units(env, first, unit.type, 1)


def injecting_queen(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.ROUND_START:
        count = 2 if golden(card) else 1
        spawn(env, (('Roach', count), ('Hydralisk', count)), origin=slot)
    elif event.kind is EventKind.ROUND_END and psionic_active(env, slot):
        p = env.state.player
        p['gv_虫后蟑螂变化总数'] = 30 if golden(card) else 15
        for target in live_slots(env):
            units = env.state.board[target].units
            roaches = sum(u.type in ('Roach', 'RoachCorpser') for u in units)
            hydras = sum(u.type in ('Hydralisk', 'HunterKiller') for u in units)
            count = min(abs(roaches - hydras), p['gv_虫后蟑螂变化总数'])
            award(env, (target,), (('Hydralisk' if roaches > hydras else 'Roach', count),))
            p['gv_虫后蟑螂变化总数'] -= count


def mutalisk_ambush(env, slot, event):
    if event.kind is EventKind.ENTER_PRE and env.state.board[event.subject].race == 1:
        award(env, (slot,), (('Mutalisk', 2 if golden(env.state.board[slot]) else 1),))
    elif event.kind is EventKind.SELF_SELL_PRE:
        value = sum(2 if u.type == 'MutaliskViper' else 1 for u in event.card.units
                    if u.type in ('Mutalisk', 'MutaliskViper'))
        hatch_bulk(env, slot, 'Mutalisk', min(value // 2, 20 if golden(event.card) else 10), extra_if_positive=True)


def infestation_abyss(env, slot, event):
    if event.kind is EventKind.ROUND_END:
        count = 4 if golden(env.state.board[slot]) else 2
        ordinary = elites = 0
        for target in live_slots(env):
            units = env.state.board[target].units
            n = min(count, sum(u.type == 'WarPig' and not u.phantom for u in units))
            m = min(count - n, sum(u.type == 'Marine' and not u.phantom for u in units))
            remove_unit(env, target, 'WarPig', n)
            remove_unit(env, target, 'Marine', m)
            elites += n
            ordinary += m
        if ordinary or elites:
            spawn_callback(env,(('InfestedTerranCampaign',ordinary),('InfestedTerranCampaignElite',elites)),slot)


def survival_of_fittest(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.ROUND_END:
        hatch(env, slot, (('HunterKiller', 2 if golden(card) else 1),))
        if len(live_slots(env, 1)) >= 6:
            take_cards(env, slot, [i for i in live_slots(env) if 2 <= env.state.board[i].tier <= (3 if golden(card) else 2)])


def blot_out_sky(env, slot, event):
    if event.kind is EventKind.ROUND_END:
        zerg = sum(env.state.board[i].race == 1 for i in adjacent(env, slot))
        gold = golden(env.state.board[slot])
        kinds = ('Corruptor', 'PrimalFlyer', 'Mutalisk')
        count = (4 if gold else 2) if zerg else (6 if gold else 3)
        if zerg:
            from .mechanics import ensure_egg
            targets = ensure_egg(env)
        else:
            targets = [slot]
        for _ in range(count):
            kind = kinds[env.rng.randint(1, 3) - 1]
            award(env, targets, ((kind, 1),))
        if zerg:
            from .events import Event
            env.events.emit(Event(EventKind.SPAWN_SELF, slot), slots=(slot,))
            env.events.emit(Event(EventKind.SPAWN_ANY, slot))
            env.state.player['gv_特殊消息被占用'] = True


def air_control(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.ROUND_END:
        hatch(env, slot, (('MutaliskViper', 2 if golden(card) else 1),))
        if len(live_slots(env, 1)) >= 3:
            for target in live_slots(env):
                for _ in range(2 if golden(card) else 1):
                    random_elite(env, target, 'Flying', 'Massive')
        if psionic_active(env, slot):
            award(env, (slot,), (('Viper', 2 if golden(card) else 1),))


def ultimate_evolution(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.SELF_ENTER:
        for target in adjacent(env, slot):
            change_family(env, target, 'Roach', 'Brutalisk2', 2 if golden(card) else 1)
    elif event.kind is EventKind.ROUND_END and len(live_slots(env, 1)) >= 5:
        for target in live_slots(env):
            for _ in range(4 if golden(card) else 2):
                random_elite(env, target, 'Biological', 'Massive')


def swarm_army(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.ROUND_END:
        if len(live_slots(env, 1)) >= 4:
            spawn(env, (('Ultralisk2', 2 if golden(card) else 1),), origin=slot)
        if len(live_slots(env, 1)) >= 6:
            award(env, (slot,), (('Queen', 6 if golden(card) else 3),))
            for _ in range(2 if golden(card) else 1):
                random_elite(env, slot, 'Massive')


def stukov(env, slot, event):
    if event.kind is EventKind.ENTER_PRE and aura(env, (43,)) == slot:
        card = env.state.board[event.subject]
        if card.tier <= 5 and card.race != 1 and card.units and card.identity != 3:
            p = env.state.player
            p['gv_斯托科夫结果'] += 1
            if any(golden(env.state.board[i]) and env.state.board[i].template_id == 43 for i in live_slots(env)) or p['gv_斯托科夫结果'] % 2 == 0:
                units = [(u.type, 1) for u in card.units if env.rules.unit_filters.nonhero_nonspecial[u.type]]
                spawn_callback(env, units, slot, left_only=True)


HANDWRITTEN = {28: explosive_nest, 29: injecting_queen, 31: mutalisk_ambush,
               35: infestation_abyss, 36: survival_of_fittest, 37: blot_out_sky,
               38: air_control, 40: ultimate_evolution, 41: swarm_army, 43: stukov}
