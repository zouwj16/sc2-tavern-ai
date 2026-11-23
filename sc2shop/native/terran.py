"""Explicit Terran card callbacks."""
from .events import Event, EventKind
from .mechanics import adjacent, aura, award, change_units, golden, live_slots, psionic_active
from .production import REACTOR_ADDONS, change_addon, elite, lab_count


def mission(env, slot, index, threshold):
    card = env.state.board[slot]
    card.custom[index] += 1
    if card.custom[index] == threshold and env.state.player['gv_玩家正在出售的卡牌'] != slot:
        repeat = 2 if index == 12 and golden(card) else 1
        for _ in range(repeat):
            env.events.emit(Event(EventKind.MISSION_SELF, slot), slots=(slot,))
            env.events.emit(Event(EventKind.MISSION_ANY, slot))
        for _ in range(repeat):
            env.events.emit(Event(EventKind.MISSION_AFTER, slot), slots=(slot,))


def good_brothers(env, slot, event):
    if event.kind is EventKind.RAPID_SELF:
        award(env, (slot,), (('Marine', 8 if golden(env.state.board[slot]) else 4),))
    elif event.kind is EventKind.SELF_SELL_POST:
        for receiver in adjacent(env, slot, right=True, left=False):
            change_addon(env, receiver)


def treasure_hunters(env, slot, event):
    if event.kind is EventKind.REFRESH_PRE:
        mission(env, slot, 8, 5)
    elif event.kind is EventKind.MISSION_SELF:
        env.discover_tier(env.state.player['gv_玩家的酒馆等级'])


def mine_field(env, slot, event):
    if event.kind is EventKind.ENTER_PRE:
        award(env, (slot,), (('Vulture', 2 if golden(env.state.board[slot]) else 1),))
    elif event.kind is EventKind.ROUND_END and aura(env, (8,)) == slot:
        from .state import Unit
        count = sum(u.type == 'Vulture' for u in env.state.board[slot].units)
        env.state.temporary_units += [Unit('SpiderMine2') for _ in range(min(count, 2000 - len(env.state.temporary_units)))]
        env.state.player['gv_玩家利用的临时卡牌数量'] = max(0, (len(env.state.temporary_units) - 1) // 200)


def hellfire_squad(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.RAPID_SELF:
        award(env, (slot,), (('HellionTank', 6 if golden(card) else 3),))
    elif event.kind is EventKind.ROUND_END and lab_count(env) >= 2:
        elite(env, (slot,), 'HellionTank', 2 if golden(card) else 1)
    elif event.kind is EventKind.TAVERN_UPGRADE:
        change_addon(env, slot)


def conscription(env, slot, event):
    if event.kind is EventKind.SELF_ENTER:
        from .production import remove_unit
        from .events import grant_units
        for target in adjacent(env, slot, 0):
            stolen = [(u.type, u.phantom) for i, u in enumerate(env.state.board[target].units, 1)
                      if i % 3 != 1 and env.rules.unit_filters.nonspecial[u.type]]
            for kind, phantom in stolen:
                remove_unit(env, target, kind)
                grant_units(env, slot, kind, 1, phantom)


def lab_security(env, slot, event):
    if event.kind is EventKind.SELF_ENTER:
        for target in adjacent(env, slot, 0):
            change_addon(env, target)


def infantry_company(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.RAPID_SELF:
        award(env, (slot,), (('Marauder', 6 if golden(card) else 3),))
    elif event.kind is EventKind.ROUND_END and psionic_active(env, slot):
        award(env, (slot,), (('GhostLaserLines', 2 if golden(card) else 1),))


def research_team(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.SELF_ENTER:
        for target in adjacent(env, slot, 0):
            change_addon(env, target)
    elif event.kind is EventKind.REFRESH_PRE:
        mission(env, slot, 9, 2)
    elif event.kind is EventKind.MISSION_SELF and card.custom[9] == 2:
        p = env.state.player
        p['gv_玩家的升级费用'] = max(0, p['gv_玩家的升级费用'] - (2 if golden(card) else 1))
    elif event.kind is EventKind.ROUND_END:
        card.custom[9] = 0


def racing(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.RAPID_SELF:
        award(env, (slot,), (('Cyclone', 4 if golden(card) else 2),))
    elif event.kind is EventKind.ENTER_PRE and env.state.board[event.subject].race == 0:
        mission(env, slot, 10, 3)
    elif event.kind is EventKind.MISSION_SELF and card.custom[10] == 3:
        for target in adjacent(env, slot, 0):
            change_addon(env, target, 'TechReactor')


def crossfire(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.RAPID_SELF:
        award(env, (slot,), (('Goliath', 6 if golden(card) else 3),))
    elif event.kind is EventKind.ROUND_END and lab_count(env) >= 4:
        award(env, (slot,), (('SiegeTank', 2 if golden(card) else 1),))


def air_academy(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.RAPID_SELF:
        award(env, (slot,), (('VikingFighter', 6 if golden(card) else 3),))
    elif event.kind is EventKind.MISSION_ANY:
        award(env, (slot,), (('Liberator', 2 if golden(card) else 1),))


def army_academy(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.RAPID_SELF:
        award(env, (slot,), (('VikingAssault', 6 if golden(card) else 3),))
    elif event.kind is EventKind.ROUND_END:
        for threshold in (3, 5):
            if lab_count(env) >= threshold:
                award(env, (slot,), (('WarHound', 2 if golden(card) else 1),))


def escort(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.ENTER_PRE:
        award(env, (slot,), (('Wraith', 2 if golden(card) else 1),))
    elif event.kind is EventKind.RAPID_SELF:
        from .mechanics import change_family
        change_family(env, slot, 'Wraith', 'MengskWraith', 4 if golden(card) else 2)
    elif event.kind is EventKind.ROUND_END and psionic_active(env, slot):
        award(env, (slot,), (('DuskWing', 2 if golden(card) else 1),))


def infantry_tanks(env, slot, event):
    if event.kind is EventKind.ROUND_END:
        count = 4 if golden(env.state.board[slot]) else 2
        targets = [i for i in live_slots(env, 0) if any(u.type in REACTOR_ADDONS for u in env.state.board[i].units)]
        award(env, targets, (('Marine', count),))
        award(env, adjacent(env, slot, 0), (('Marine', count),))


def stetmann(env, slot, event):
    if event.kind is EventKind.SELF_ENTER:
        for target in adjacent(env, slot, 0, left=True, right=False):
            change_addon(env, target, 'TechReactor')
    elif event.kind is EventKind.RAPID_SELF:
        for kind in ('Goliath', 'VikingAssault'):
            elite(env, adjacent(env, slot), kind, 6 if golden(env.state.board[slot]) else 3)


def tychus(env, slot, event):
    if event.kind is EventKind.ROUND_END:
        for target in live_slots(env):
            for kind in ('Marine', 'Marauder'):
                elite(env, (target,), kind, 5 if golden(env.state.board[slot]) else 3)


def foreign_legion(env, slot, event):
    if event.kind is EventKind.SELF_ENTER:
        from .production import remove_unit
        for target in adjacent(env, slot):
            strength = sum((2 if u.type == 'WarPig' else 1) for u in env.state.board[target].units
                           if u.type in ('Marine', 'WarPig') and not u.phantom)
            if strength >= 5:
                for kind in ('Marine', 'WarPig'):
                    remove_unit(env, target, kind, -1)
                award(env, (target,), (('Marine', strength % 5), ('TaurenSpaceMarine', strength // 5)))


def rangers(env, slot, event):
    if event.kind is EventKind.ADDON_ANY:
        award(env, (event.subject,), (('RaynorCommando', 2 if golden(env.state.board[slot]) else 1),))


def imperial_fleet(env, slot, event):
    card = env.state.board[slot]
    if event.kind in (EventKind.ENTER_PRE, EventKind.SELL_POST):
        mission(env, slot, 12, 6)
    elif event.kind is EventKind.MISSION_SELF and card.custom[12] == 6:
        award(env, (slot,), (('Battlecruiser2', 1),))
        card.custom[12] = 0
    elif event.kind is EventKind.ROUND_END and lab_count(env) >= 4:
        award(env, (slot,), (('DuskWing', 6 if golden(card) else 3),))


def steel_flood(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.RAPID_SELF:
        award(env, (slot,), (('ThorAP2', 2 if golden(card) else 1),))
    elif event.kind is EventKind.ROUND_END:
        for _ in range(lab_count(env) * (2 if golden(card) else 1)):
            available = {kind: [i for i in live_slots(env) if any(u.type == kind for u in env.state.board[i].units)]
                         for kind in ('SiegeTank', 'WarHound')}
            first, second = ('SiegeTank', 'WarHound') if env.rng.uniform(0, 100) <= 50 else ('WarHound', 'SiegeTank')
            kind = first if available[first] else second
            if available[kind]:
                target = available[kind][env.rng.randint(1, len(available[kind])) - 1]
                elite(env, (target,), kind, 1)


def warfield(env, slot, event):
    if event.kind is EventKind.ROUND_END:
        for target in live_slots(env):
            change_units(env, target, 'WarPig', 'MengskMarauder', 2 if golden(env.state.board[slot]) else 1)
    elif event.kind is EventKind.SELL_PRE and event.card.race == 0 and aura(env, (22,)) == slot:
        p = env.state.player
        cap = 2 if golden(env.state.board[slot]) else 1
        if p['gv_沃菲尔德触发次数'] < cap:
            from .events import grant_units
            units = [u for u in event.card.units if env.rules.unit_filters.nonspecial[u.type]]
            for unit in units:
                grant_units(env, slot, unit.type, 1, unit.phantom)
            if units:
                p['gv_沃菲尔德触发次数'] += 1


HANDWRITTEN = {2: good_brothers, 4: hellfire_squad, 5: conscription, 6: lab_security,
               7: infantry_company, 9: research_team, 10: racing, 11: crossfire,
               12: air_academy, 13: army_academy, 14: escort, 15: infantry_tanks,
               16: stetmann, 17: tychus, 19: foreign_legion, 20: rangers, 21: imperial_fleet,
               3: treasure_hunters, 8: mine_field, 18: steel_flood, 22: warfield}
