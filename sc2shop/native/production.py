"""Handwritten addon, production and elite-unit economy operations."""
from .mechanics import adjacent, award, change_units, golden, live_slots, same_units, has_role


REACTOR_PRODUCTS = {2: ('Marine',), 6: ('Marine',), 7: ('Marauder',),
                    17: ('WarPig', 'Medivac'), 19: ('TaurenSpaceMarine',),
                    20: ('RaynorCommando',), 124: ('Spectre',), 128: ('Firebat',),
                    135: ('NovaSword',)}
REACTOR_ADDONS = frozenset(('Reactor', 'TechReactor'))
TECH_LAB_ADDONS = frozenset(('TechLab', 'TechReactor'))


def addon_counts(env):
    counts = [[0, 0, 0] for _ in range(8)]
    for slot in live_slots(env):
        for unit in env.state.board[slot].units:
            if unit.type in REACTOR_ADDONS:
                counts[slot][0] += 1
            if unit.type in TECH_LAB_ADDONS:
                counts[slot][1] += 1
            if unit.type == 'TechReactor':
                counts[slot][2] += 1
    for slot in live_slots(env):
        if counts[slot][2]:
            for receiver in adjacent(env, slot):
                counts[receiver][0] = max(1, counts[slot][0])
                counts[receiver][1] = max(1, counts[slot][1])
    env.state.player['gv_是否需要重载挂件'] = False
    return counts


def lab_count(env):
    return physical_labs(env)


def physical_labs(env):
    return sum(unit.type in TECH_LAB_ADDONS and not unit.phantom
               for slot in live_slots(env) for unit in env.state.board[slot].units)


def elite(env, slots, kind, count):
    variants = {row['lv_原类型']: row['lv_精英变种']
                for row in env.rules.static_arrays['gv_精英单位类型']['values'].values()}
    for slot in slots:
        candidates = [u.type for u in env.state.board[slot].units
                      if u.type in variants and (kind == 'Allunits' or same_units(u.type, kind))]
        if count >= 0:
            candidates = candidates[:count]
        for original in candidates:
            change_units(env, slot, original, variants[original], phantoms=False)


def fix_addons(env, slot):
    card = env.state.board[slot]
    cap = 200 if card.template_id == -1 else 1
    kept = 0
    for kind in ('HiveMindEmulator', 'TechReactor', 'TechLab', 'Reactor'):
        index = 0
        while index < len(card.units):
            if card.units[index].type != kind:
                index += 1
            elif kept < cap:
                kept += 1
                index += 1
            else:
                # The source swaps only the type, retaining this slot's phantom.
                card.units[index].type = card.units[-1].type
                card.units.pop()


def change_addon(env, slot, replacement=None, force=False):
    from .events import Event, EventKind
    for unit in env.state.board[slot].units:
        if unit.type not in ('Reactor', 'TechLab') and not (force and unit.type == 'TechReactor'):
            continue
        target = replacement or ('TechLab' if unit.type == 'Reactor' else 'Reactor')
        if target != unit.type:
            original = unit.type
            unit.type = target
            # The display marker constructor consumes one random angle.
            env.rng.uniform(0, 360)
            if any(u.type == original and not u.phantom for u in env.state.board[slot].units):
                env.rng.uniform(0, 360)
            env.state.player['gv_是否需要重载挂件'] = True
            env.events.emit(Event(EventKind.ADDON_SELF, slot), slots=(slot,))
            env.events.emit(Event(EventKind.ADDON_ANY, slot))
            # The locked rules have gv__20=False: changing an addon also
            # executes the card's rapid production, after addon listeners.
            rapid(env, slot)
            break


def rapid(env, slot):
    from .events import Event, EventKind
    env.events.emit(Event(EventKind.RAPID_SELF, slot), slots=(slot,))
    card = env.state.board[slot]
    if card and card.behavior == 'template' and any(
            role.template in (2,4,7,10,11,12,13,14,16,18,117,124,135)
            or role.template == 140 and role.variant for role in card.rules):
        env.events.emit(Event(EventKind.RAPID_ANY, slot))


def round_production(env, slot):
    env.state.player['gv_反应堆额外生产已更新'] = True
    card = env.state.board[slot]
    if not card:
        return
    real = [u.type for u in card.units if not u.phantom]
    reactor = any(kind in REACTOR_ADDONS for kind in real)
    if reactor and card.behavior == 'template':
        products = next((REACTOR_PRODUCTS[role.template] for role in card.rules if role.template in REACTOR_PRODUCTS), ())
        for product in products:
            award(env, (slot,), ((product, 2 if card.gold else 1),))
    if reactor and card.behavior == 'outlaw':
        award(env,(slot,),(('WarPig' if card.custom5>=5 else 'Marine',1),))
    if 'TechReactor' in real and card.behavior == 'template':
        rapid(env, slot)
    if env.state.player['gv_玩家的晶体矿数'] > 0:
        for _ in range(real.count('YagdraEggBig')):
            template = env.pool.draw(env.rng, -min(6, env.state.player['gv_玩家的晶体矿数']))
            if template:
                definition = env.rules.templates[template].data
                for index in range(1, definition['lv_units'] + 1):
                    kind = definition['lv_unitType']['values'][str(index)]
                    if kind and not env.rules.units[kind]['attributes']['Structure']:
                        award(env, (slot,), ((kind, 1),))
                env.pool.return_card(template)
    if has_role(card, (163,)):
        env.state.player['gv_核弹计数器新'] += 1


def remove_unit(env, slot, kind, count=1, real_only=False):
    card = env.state.board[slot]
    remaining, removed = [], 0
    for unit in card.units:
        if unit.type == kind and (not real_only or not unit.phantom) and (count < 0 or removed < count):
            removed += 1
        else:
            remaining.append(unit)
    card.units = remaining
    if removed:
        env.state.player['gv_刚才卡牌单位变更_ui用'] = True
    return removed


def exchange(env, slot, original, replacement, ratio):
    from .state import Unit
    card = env.state.board[slot]
    count = sum(u.type == original and not u.phantom for u in card.units)
    output = int(count // ratio)
    for _ in range(output):
        if env.rules.unit_filters.nonspecial[replacement]:
            env.rng.uniform(0, 360)  # Display creation consumes source game RNG.
    index = 0
    while index < len(card.units):
        if card.units[index].type == original and not card.units[index].phantom:
            card.units[index] = card.units[-1]
            card.units.pop()
        else:
            index += 1
    card.units += [Unit(original) for _ in range(int(count % ratio) if ratio >= 1 else 0)]
    card.units += [Unit(replacement) for _ in range(output)]
