"""Explicit Protoss card callbacks and queued warp operations."""
from .events import Event, EventKind, grant_units
from .mechanics import (adjacent, aura, award, change_units, golden, live_slots,
                        mass_cycles, powered, psionic_active, remove_card, warp, warp_target, has_role)
from .production import elite, remove_unit
from .state import TargetKind, TargetRequest
from .upgrades import add
from .zerg import random_elite


def finish_warp(env, queued, origin):
    for slot, kind in queued:
        grant_units(env, slot, kind, 1)
    targets = sorted({slot for slot, _ in queued})
    for target in targets:
        env.events.emit(Event(EventKind.WARP_SELF, target), slots=(target,))
    if targets:
        env.events.emit(Event(EventKind.WARP_ANY, origin))
        env.state.player['gv_特殊消息被占用'] = True


def shuffled_warp_targets(env):
    targets = live_slots(env, 2)
    beacon = next((i for i in targets if has_role(env.state.board[i], (48,))), 0)
    if beacon:
        targets = [beacon]
    shuffled = []
    for target in targets:
        shuffled.append(target)
        index = env.rng.randint(1, len(shuffled)) - 1
        shuffled[-1], shuffled[index] = shuffled[index], shuffled[-1]
    env.state.random_candidates = shuffled
    return shuffled


def power_center(env, slot, event):
    if event.kind is EventKind.TAVERN_UPGRADE:
        award(env, (slot,), (('Pylon', 2 if golden(env.state.board[slot]) else 1),))


def warp_beacon(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.ROUND_END:
        if psionic_active(env, slot):
            # The new map uses one bulk grant: gold triggers the aura once.
            grant_units(env, slot, 'VoidPylon', 2 if golden(card) else 1)
        if len(card.units) == 200:
            card.behavior = 'inert'
            card.effect_text = ''


def dragoons(env, slot, event):
    if event.kind is EventKind.ROUND_END:
        award(env, (slot,), (('Part', 4 if golden(env.state.board[slot]) else 2),))
    elif event.kind is EventKind.SELF_SELL_PRE:
        count = sum(u.type == 'Part' and not u.phantom for u in event.card.units)
        warp_target(env)  # Outer callback selector precedes its inner warp.
        warp(env, (('Dragoon', count),))


def return_to_battle(env, slot, event):
    if event.kind is EventKind.SELF_ENTER:
        elite_types = {row['lv_精英变种'] for row in env.rules.static_arrays['gv_精英单位类型']['values'].values()}
        cap = 4 if golden(env.state.board[slot]) else 2
        for target in live_slots(env, 2):
            count = 0
            for unit in tuple(env.state.board[target].units):
                if env.rules.unit_filters.biological[unit.type]:
                    replacement = ('ImmortalAiur' if env.rules.unit_filters.heroic[unit.type]
                                   else 'ImmortalShakuras' if unit.type in elite_types else 'Immortal')
                    change_units(env, target, unit.type, replacement)
                    count += 1
                    if count >= cap:
                        break


def blades_of_aiur(env, slot, event):
    if event.kind is EventKind.SELF_ENTER:
        env._start_target(TargetRequest(slot, TargetKind.ADD_PYLONS,
                          'gt_E5BA94E794A8E69588E69E9C_E889BEE5B094E4B98BE58883_Func'))


def fenix(env, slot, event):
    if event.kind is EventKind.ROUND_END:
        budget = 12 if golden(env.state.board[slot]) else 6
        changes = {'Zealot': 'ZealotAiur', 'ZealotPurifier': 'ZealotAiur2',
                   'Adept': 'ZealotAiur', 'AdeptElite': 'ZealotAiur2'}
        for target in [slot] + adjacent(env, slot):
            for unit in tuple(env.state.board[target].units):
                if budget > 0 and unit.type in changes:
                    change_units(env, target, unit.type, changes[unit.type], phantoms=False)
                    budget -= 1
        for _ in mass_cycles(env, slot, 4):
            award(env, (slot,), (('Dragoon', 4 if golden(env.state.board[slot]) else 2),))


def biomass_power(env, slot, event):
    if event.kind is EventKind.ROUND_END:
        repetitions = 0
        zerg = live_slots(env, 1)
        if zerg:
            target = zerg[0]
            value = env.state.board[target].power(env.rules, (), env.state.positions['gv_献祭卡牌额外资源'][target])
            repetitions = int(value) // 1000 + 1
            remove_card(env, target)
        targets = shuffled_warp_targets(env)
        if targets:
            count = 3 if golden(env.state.board[slot]) else 2
            for _ in range(repetitions):
                queued = [(targets[env.rng.randint(1, len(targets)) - 1], kind)
                          for kind in ('Roach', 'Pylon') for _ in range(count)]
                finish_warp(env, queued, slot)


def purifier_legion(env, slot, event):
    if event.kind is EventKind.ROUND_END:
        count = 2 if golden(env.state.board[slot]) else 1
        for _ in range(min(2, powered(env, slot) // 6)):
            for target in live_slots(env):
                for _ in range(count):
                    random_elite(env, target, excluded='Massive')
        if len(live_slots(env, 2)) >= 6 and aura(env, (60,)) == slot:
            if len(env.state.board[slot].units) == 200:
                return
            elites = {row['lv_精英变种'] for row in env.rules.static_arrays['gv_精英单位类型']['values'].values()}
            for target in live_slots(env, 2):
                if target == slot:
                    continue
                other = env.state.board[target]
                units = [u.type for u in other.units if not u.phantom and u.type in elites]
                phantoms = [u.phantom for u in other.units]
                for index, kind in enumerate(units):
                    grant_units(env, slot, kind, 1, phantoms[index])
                    remove_unit(env, target, kind)
                    if len(env.state.board[slot].units) == 200:
                        return


def dark_prelate(env, slot, event):
    if event.kind in (EventKind.SELF_ENTER, EventKind.ROUND_END):
        if event.kind is EventKind.SELF_ENTER:
            add(env, slot, 3)
        variants = {row['lv_原类型']: row['lv_精英变种']
                    for row in env.rules.static_arrays['gv_精英单位类型']['values'].values()}
        for target in live_slots(env):
            if any(u.type == 'VoidPylon' for u in env.state.board[target].units):
                for _ in range(2 if golden(env.state.board[slot]) else 1):
                    candidates = [u.type for u in env.state.board[target].units if not u.phantom and u.type in variants]
                    if candidates:
                        # Source resolves equal highest values to the last type.
                        best = max(enumerate(candidates), key=lambda row: (env.rules.unit_value(row[1]), row[0]))[1]
                        change_units(env, target, best, variants[best], phantoms=False)


def artanis(env, slot, event):
    if event.kind is EventKind.ROUND_END:
        award(env, (slot,), (('ZealotAiur2', 2),))
        if golden(env.state.board[slot]):
            award(env, (slot,), (('ArtanisVoid', 2),))
    elif event.kind is EventKind.SELF_SELL_PRE:
        env.rng.uniform(0, 100)  # The voice-line choice consumes game RNG.


def purify_all(env, slot, event):
    if event.kind is EventKind.ROUND_END:
        count = 2 if golden(env.state.board[slot]) else 1
        for _ in mass_cycles(env, slot, 4):
            warp(env, (('ZealotPurifier', count),))
        queued = []
        for _ in range(min(2, powered(env, slot) // 7) * count):
            target = warp_target(env)
            if target:
                queued.append((target[0], 'ColossusPurifier2'))
        finish_warp(env, queued, slot)


HANDWRITTEN = {47: power_center, 48: warp_beacon, 50: dragoons, 53: return_to_battle,
               54: blades_of_aiur, 57: fenix, 59: biomass_power, 60: purifier_legion,
               61: dark_prelate, 64: artanis, 66: purify_all}
