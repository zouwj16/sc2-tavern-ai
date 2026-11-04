"""Explicit economy operations shared by handwritten card functions.

Arguments are game objects and business values, never effect strings or source
syntax. Card functions choose their targets and call these operations directly.
"""
from .state import Card, Unit


TARGETED = frozenset((5, 9, 16, 19, 20, 27, 31, 33, 34, 38, 40, 44, 47, 53,
                     57, 63, 64, 68, 72, 74, 76, 77, 80, 81, 83, 84, 85, 91,
                     97, 106, 120, 130, 133, 161, 169)) - {91}
DARK_CONTAINERS = frozenset(range(95, 101))
PSIONIC = frozenset((7, 14, 29, 38, 48, 56, 69, 74, 76, 77, 135))

MORPH_PARTNERS = {'VikingFighter':'VikingAssault', 'VikingAssault':'VikingFighter',
                  'SiegeTank':'SiegeTankSieged', 'SiegeTankSieged':'SiegeTank',
                  'SiegeBreaker':'SiegeBreakerSieged', 'SiegeBreakerSieged':'SiegeBreaker',
                  'MengskVikingFighter':'MengskVikingAssault', 'MengskVikingAssault':'MengskVikingFighter'}


def same_units(actual, requested):
    return actual == requested or MORPH_PARTNERS.get(actual) == requested


def has_role(card, templates):
    return card.behavior == 'template' and any(role.template in templates for role in card.rules)


def psionic(card):
    return card.behavior == 'queen' or has_role(card, PSIONIC)


def dark_container(card):
    return has_role(card, DARK_CONTAINERS) or card.dark_container and card.behavior == 'template'


def golden(card):
    return bool(card and card.gold and card.identity != 8)


def live_slots(env, race=None):
    return [i for i in range(1, 8) if env.state.board[i] and env.state.board[i].template_id != 0
            and (race is None or env.state.board[i].race == race)]


def adjacent(env, origin, race=None, left=True, right=True):
    return [i for i in ((origin - 1 if left else 0), (origin + 1 if right else 0))
            if 1 <= i <= 7 and env.state.board[i] and env.state.board[i].template_id != 0
            and (race is None or env.state.board[i].race == race)]


def deployment_moves(board, slot):
    """Moves made before inserting a card, preferring an empty slot on the right."""
    if board[slot] is None:
        return []
    empty = next((i for i in range(slot, 8) if board[i] is None), 0)
    if empty:
        return [(i - 1, i) for i in range(empty, slot, -1)]
    empty = next(i for i in range(slot, 0, -1) if board[i] is None)
    return [(i + 1, i) for i in range(empty, slot)]


def aura(env, templates):
    candidates = [i for i in live_slots(env) if (any(role.template in templates for role in env.state.board[i].rules) or 64 in templates and env.state.board[i].artanis_guard)
                  and env.state.board[i].behavior == 'template']
    return next((i for i in candidates if golden(env.state.board[i])), candidates[0] if candidates else 0)


def powered(env, slot):
    energetic = aura(env, (126,))
    multiplier = (3 if golden(env.state.board[energetic]) else 2) if energetic else 1
    return sum(1 if unit.type == 'Pylon' else multiplier if unit.type == 'VoidPylon' else 0
               for position in live_slots(env) if abs(position - slot) <= env.state.player['gv_能量场范围']
               for unit in env.state.board[position].units if not unit.phantom)


def psionic_active(env, slot):
    card = env.state.board[slot]
    return any(env.state.board[i].tier > card.tier and psionic(env.state.board[i]) for i in live_slots(env))


def mass_count(env, slot, threshold):
    strength = powered(env, slot)
    return 0 if strength < threshold else min(2, strength // threshold) + bool(aura(env, (64,)))


def mass_cycles(env, slot, threshold):
    from .events import Event, EventKind
    count = mass_count(env, slot, threshold)
    for index in range(count):
        yield index
    if count:
        for _ in range(count):
            env.events.emit(Event(EventKind.MASS_SELF, slot), slots=(slot,))
        env.events.emit(Event(EventKind.MASS_ANY, slot))
        env.state.player['gv_特殊消息被占用'] = True


def award(env, slots, units):
    from .events import grant_units
    with env.auxiliary_state():
        for slot in slots:
            for kind, count in units:
                for _ in range(max(0, count)):
                    grant_units(env, slot, kind, 1)


def change_units(env, slot, original, replacement, count=1, phantoms=True):
    from .events import Event, EventKind
    card = env.state.board[slot]
    changed = 0
    for unit in card.units:
        if same_units(unit.type, original) and (phantoms or not unit.phantom):
            unit.type = replacement
            changed += 1
            if original in ('Pylon', 'VoidPylon', 'Reactor', 'TechLab', 'TechReactor') and any(
                    other.type == original and not other.phantom for other in card.units):
                env.rng.uniform(0, 360)
            if count >= 0 and changed >= count:
                break
    if changed:
        env.state.player['gv_刚才卡牌单位变更_ui用'] = True
        from .upgrades import sacrifice
        if 1 in card.upgrades:
            sacrifice(env, slot)
    return changed


def change_family(env, slot, original, replacement, count=-1):
    """A family conversion retains an elite source's elite result and phantom."""
    variants = {row['lv_原类型']: row['lv_精英变种']
                for row in env.rules.static_arrays['gv_精英单位类型']['values'].values()}
    changed = 0
    for unit in tuple(env.state.board[slot].units):
        if count >= 0 and changed >= count:
            break
        # Promoting to the source's own elite variant excludes units already
        # promoted; they must not consume the conversion quota again.
        if (same_units(unit.type, original) or
                unit.type == variants.get(original) and replacement != variants.get(original)):
            result = variants.get(replacement, replacement) if unit.type == variants.get(original) else replacement
            changed += change_units(env, slot, unit.type, result)
    return changed


def gain_dark(env, slot, amount):
    from .events import Event, EventKind
    if not amount:
        return
    env.state.board[slot].custom2 += amount
    if amount > 0:
        env.events.emit(Event(EventKind.DARK_SELF, slot), slots=(slot,))
        fleet = next((i for i in live_slots(env) if has_role(env.state.board[i], (100,))), 0)
        if fleet == slot:
            forwarded = amount * (2 if golden(env.state.board[slot]) else 1)
            for receiver in live_slots(env):
                if receiver != slot and receiver != env.state.player['gv_玩家正在出售的卡牌'] and dark_container(env.state.board[receiver]):
                    gain_dark(env, receiver, forwarded)
        env.events.emit(Event(EventKind.DARK_ANY, slot))


def lost_card(env, slot, card):
    for name in ('gv_献祭卡牌额外资源', 'gv_献祭生命值'):
        env.state.positions[name][slot] = 0
    if card.template_id in (-1, -2):
        return
    for neighbor in adjacent(env, slot):
        receiver = env.state.board[neighbor]
        if dark_container(receiver):
            gain_dark(env, neighbor, 2 if card.tier > 3 else 1)


def remove_card(env, slot, return_to_pool=True, notify=True):
    card = env.state.board[slot]
    if card is None:
        return
    if return_to_pool and card.template_id > 0:
        for _ in range(3 if golden(card) else 1):
            env.pool.return_card(card.template_id)
    env.state.board[slot] = None
    from dataclasses import replace
    env.state.retired_cards[slot] = replace(card, template_id=0, identity=5, location=0)
    env.state.positions['gv_空降计数器'][slot] = 0
    if notify:
        from dataclasses import replace
        lost_card(env, slot, replace(card, template_id=0))
    p = env.state.player
    if p['gv_玩家已选择的卡牌'] == slot:
        p['gv_玩家已选择的卡牌'] = 0
    p['gv_是否需要重载挂件'], p['gv_反应堆额外生产已更新'] = True, False


def ensure_egg(env):
    eggs = [i for i in live_slots(env) if env.state.board[i].template_id == -1]
    if not eggs:
        slot = next((i for i in range(1, 8) if not env.state.board[i]), 0)
        if slot:
            # Both source constructors allocate an ID: two increments.
            env.state.next_board_id += 2
            metadata = env.rules.generated['egg']
            env.state.player['gv_玩家的上一个新场上卡牌当时的位置'] = slot
            env.state.board[slot] = Card(-1, metadata['name'], 0, 1, 7, 0, [], [],
                                         metadata['effect_text'], location=slot,
                                         instance_id=env.state.next_board_id, gold=True, behavior='egg')
            for name in ('gv_献祭卡牌额外资源', 'gv_献祭生命值'):
                env.state.positions[name][slot] = 0
            eggs = [slot]
    return eggs


def spawn(env, units, origin=0):
    from .events import Event, EventKind
    eggs = ensure_egg(env)
    for slot in eggs:
        award(env, (slot,), units)
        subject = slot
        env.events.emit(Event(EventKind.SPAWN_SELF, subject), slots=(subject,))
        env.events.emit(Event(EventKind.SPAWN_ANY, subject))
        env.state.player['gv_特殊消息被占用'] = True


def spawn_callback(env, units, origin, left_only=False):
    """Direct card callbacks complete once, even when no egg can receive units."""
    from .events import Event, EventKind, grant_units
    eggs = ensure_egg(env) if any(count > 0 for _, count in units) else []
    if left_only:
        eggs = eggs[:1]
    for kind, count in units:
        for _ in range(max(0,count)):
            for egg in eggs:
                grant_units(env,egg,kind,1)
    env.events.emit(Event(EventKind.SPAWN_SELF,origin),slots=(origin,))
    env.events.emit(Event(EventKind.SPAWN_ANY,origin))
    env.state.player['gv_特殊消息被占用'] = True


def hatch(env, origin, units):
    from .events import Event, EventKind
    targets = adjacent(env, origin, race=None if env.state.hero == '虫后' else 1)
    zagara = aura(env, (44,))
    if zagara:
        if golden(env.state.board[zagara]):
            award(env, (zagara,), (('BroodLord', 1),))
        targets.append(zagara)  # Intentional duplicate if already adjacent.
    hatchery = aura(env, (34,))
    for slot in targets:
        adjusted = list(units)
        if slot == hatchery and adjusted:
            kind, count = adjusted[0]
            adjusted[0] = (kind, count + (3 if golden(env.state.board[slot]) else 2))
        for kind, _ in adjusted:
            if env.rules.unit_value(kind) > env.rules.unit_value(env.state.highest_hatched):
                env.state.highest_hatched = kind
        award(env, (slot,), adjusted)
        env.events.emit(Event(EventKind.HATCH_SELF, slot), slots=(slot,))
        env.events.emit(Event(EventKind.HATCH_ANY, slot))
        env.state.player['gv_特殊消息被占用'] = True


def hatch_bulk(env, origin, kind, count, extra_zagara=False, extra_if_positive=False):
    """Handwritten callback hatching: one bulk grant and completion per receiver."""
    targets = adjacent(env, origin, race=None if env.state.hero == '虫后' else 1)
    zagara = aura(env, (44,))
    if zagara:
        if golden(env.state.board[zagara]):
            from .events import grant_units
            grant_units(env, zagara, 'BroodLord', 1)
        targets.append(zagara)
    hatchery = aura(env, (34,))
    for target in targets:
        bonus = (3 if golden(env.state.board[target]) else 2) if target == hatchery else 0
        hatch_same(env, target, kind, count + bonus)
        if extra_zagara and zagara and golden(env.state.board[zagara]):
            from .events import grant_units
            grant_units(env, zagara, 'BroodLord', 1)
    if extra_if_positive and count > 0 and zagara and golden(env.state.board[zagara]):
        from .events import grant_units
        grant_units(env, zagara, 'BroodLord', 1)


def hatch_egg(env, slot):
    card = env.state.board[slot]
    race = None if env.state.hero == '虫后' else 1
    if len(adjacent(env, slot, race=race)) < 2:
        return
    units = [(unit.type, 1) for unit in card.units if not unit.phantom
             and (env.state.player['gv_虫卵可孵化任何单位'] or
                  (env.rules.unit_filters.infestor_hatchable if env.state.hero == '感染虫'
                   else env.rules.unit_filters.biological)[unit.type])]
    targets = adjacent(env, slot, race=race)
    zagara = aura(env, (44,))
    if zagara:
        targets.append(zagara)
    hatchery = aura(env, (34,))
    for target in targets:
        for kind, _ in units:
            hatch_same(env, target, kind, 1)
        if units and target == hatchery:
            hatch_same(env, target, units[-1][0], 3 if golden(env.state.board[target]) else 2)
    env.change_minerals(1)
    if zagara and golden(env.state.board[zagara]):
        award(env, (zagara,), (('BroodLord', 1),))
    remove_card(env, slot)


def hatch_same(env, slot, kind, count):
    from .events import Event, EventKind, grant_units
    grant_units(env, slot, kind, count)
    if env.rules.unit_value(kind) > env.rules.unit_value(env.state.highest_hatched):
        env.state.highest_hatched = kind
    env.events.emit(Event(EventKind.HATCH_SELF, slot), slots=(slot,))
    env.events.emit(Event(EventKind.HATCH_ANY, slot))
    env.state.player['gv_特殊消息被占用'] = True


def warp_target(env):
    targets = live_slots(env, race=2)
    beacon = next((i for i in targets if has_role(env.state.board[i], (48,))), 0)
    if beacon:
        return [beacon]
    # Explicit warp_empty_receiver_v1: an empty receiver set consumes no RNG.
    if not targets:
        return []
    index = env.rng.randint(1, len(targets)) - 1
    return [targets[index]]


def warp(env, units, repetitions=1):
    from .events import Event, EventKind
    for slot in warp_target(env):
        for _ in range(repetitions):
            award(env, (slot,), units)
            env.events.emit(Event(EventKind.WARP_SELF, slot), slots=(slot,))
            env.events.emit(Event(EventKind.WARP_ANY, slot))
            env.state.player['gv_特殊消息被占用'] = True


def project(env, slot):
    from .events import Event, EventKind
    card = env.state.board[slot]
    if not card.unit_type3:
        card.unit_type3 = True
        env.events.emit(Event(EventKind.GAIN_SHADOW_ANY, slot))


def gain_shadow(env, slot):
    from .events import Event, EventKind
    card = env.state.board[slot]
    card.custom6 = min(5, card.custom6 + 1)
    env.events.emit(Event(EventKind.GAIN_SHADOW_SELF, slot), slots=(slot,))


def projection_round(env, slot):
    from .events import Event, EventKind
    races = {env.state.board[i].race for i in live_slots(env)}
    target = 3 if 4 in races else len(races.intersection(range(4))) - 1
    card = env.state.board[slot]
    if card.custom6 < target:
        gain_shadow(env, slot)
    elif card.custom6 > target and card.custom6 > 0:
        card.custom6 -= 1
        env.events.emit(Event(EventKind.LOSE_SHADOW_SELF, slot), slots=(slot,))


def take_cards(env, receiver, targets, inherit_upgrades=True, notify=True):
    from .events import Event, EventKind, grant_units
    from .upgrades import add
    targets = [i for i in targets if i != receiver and env.state.board[i]]
    for target in targets:
        env.events.emit(Event(EventKind.TAKEN_SELF, target), slots=(target,))
        for unit in tuple(env.state.board[target].units):
            if not unit.phantom and env.rules.unit_filters.nonspecial[unit.type]:
                grant_units(env, receiver, unit.type, 1)
    for target in targets:
        if inherit_upgrades:
            for upgrade in tuple(env.state.board[target].upgrades):
                add(env, receiver, upgrade)
        if notify:
            env.events.emit(Event(EventKind.TAKEN_ANY, target))
            env.state.player['gv_本回合夺取发生次数'] += 1
        remove_card(env, target)
