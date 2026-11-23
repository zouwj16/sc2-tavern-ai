"""Handwritten mixed-pack manufacturing and economy effects."""
from .events import EventKind, grant_units
from .mechanics import (adjacent, aura, award, change_units, golden, hatch,
                        live_slots, powered, psionic_active, remove_card,
                        spawn, take_cards, warp)
from .production import REACTOR_ADDONS, change_addon, exchange, lab_count, remove_unit


def manufacture(env, slot, price, product, amount):
    card = env.state.board[slot]
    if sum(u.type == 'Part' and not u.phantom for u in card.units) >= price:
        remove_unit(env, slot, 'Part', price)
        award(env, (slot,), ((product, amount),))


def shadow_shield(env, slot, event):
    if event.kind in (EventKind.GAIN_SHADOW_ANY, EventKind.ROUND_END):
        grant_units(env, slot, 'Part', sum(env.state.board[i].unit_type3 for i in live_slots(env)))
    if event.kind is EventKind.ROUND_END:
        for _ in range(2):
            manufacture(env, slot, 4, 'ImmortalShadow', 2 if golden(env.state.board[slot]) else 1)


def mining(env, slot, event):
    if event.kind is EventKind.ROUND_END:
        price = 1 if golden(env.state.board[slot]) else 3
        if env.state.player['gv_玩家的晶体矿数'] >= price:
            from .upgrades import add
            env.change_minerals(-price)
            add(env, slot, 25)


def imperial_elite(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.RAPID_SELF:
        award(env, (slot,), (('HellionTank2', 2 if golden(card) else 1),))
    elif event.kind is EventKind.ROUND_END:
        reactors = sum(u.type in REACTOR_ADDONS and not u.phantom
                       for i in live_slots(env) for u in env.state.board[i].units)
        award(env, (slot,), (('HellionTank2', reactors // (2 if golden(card) else 3)),))


def death_grip(env, slot, event):
    card, p = env.state.board[slot], env.state.player
    if event.kind is EventKind.ENTER_PRE:
        if not p['gv_奖励触发器_死亡之握已经记录过首张卡牌']:
            p['gv_奖励触发器_死亡之握已经记录过首张卡牌'] = True
            p['gv_奖励触发器_死亡之握已经记录的卡牌种族'] = env.state.board[event.subject].race
        card.race = p['gv_奖励触发器_死亡之握已经记录的卡牌种族']
    elif event.kind is EventKind.ROUND_END and aura(env, (118,)) == slot:
        for good in range(1, 9):
            template = env.state.shop[good]
            if not template or env.rules.templates[template].race != card.race:
                continue
            data = env.rules.templates[template].data
            for index in range(1, data['lv_units'] + 1):
                kind = data['lv_unitType']['values'][str(index)]
                if kind in env.rules.generated['addon_units']:
                    if not any(u.type in env.rules.generated['addon_units'] for u in card.units):
                        award(env, (slot,), ((kind, 1),))
                elif env.rules.unit_filters.nonhero_nonspecial[kind] or kind == 'VoidPylon':
                    award(env, (slot,), ((kind, 2 if golden(card) else 1),))
            env._clear_good(good, return_to_pool=True)


def clear_rifts(env, slot, event):
    if event.kind is EventKind.TAVERN_UPGRADE:
        for _ in range(2 if golden(env.state.board[slot]) else 1):
            real = [u.type for u in env.state.board[slot].units if not u.phantom]
            roach = 'Roach' if 'Roach' in real else 'RoachCorpser' if 'RoachCorpser' in real else None
            if 'VoidRift2' in real and roach:
                remove_unit(env, slot, roach)
                remove_unit(env, slot, 'VoidRift2')
                spawn(env, (('Brutalisk2', 1),), origin=slot)


def iron_army(env, slot, event):
    if event.kind is EventKind.ROUND_END:
        award(env, (slot,), (('Part', sum(env.state.board[i].unit_type3 for i in live_slots(env))),))
        award(env, (slot,), (('Part', sum(env.state.board[i].race in (0, 4) for i in live_slots(env))),))
        manufacture(env, slot, 10, 'HybridGeneral', 1)


def endless_swarm(env, slot, event):
    if event.kind is EventKind.SELF_ENTER:
        if any(not env.state.shop[i] for i in range(9, 15)):
            from .state import ChoiceOption
            candidates = []
            for value in range(154, 161):
                candidates.append(value)
                selected = env.rng.randint(1, len(candidates)) - 1
                candidates[-1], candidates[selected] = candidates[selected], candidates[-1]
            env.state.random_candidates = candidates
            choice = env._new_choice('Param/Value/5943C286')
            choice.return_unselected = False
            choice.options = tuple(ChoiceOption(1, value, affected=1) for value in candidates[:2])
    elif event.kind is EventKind.ROUND_END:
        hatch(env, slot, (('SwarmHostMP', 2 if golden(env.state.board[slot]) else 1),))


def copy_center(env, slot, event):
    if event.kind is EventKind.RAPID_SELF:
        for good in range(9, 15):
            template = env.state.shop[good]
            if not template:
                continue
            data = env.rules.templates[template].data
            units = data['lv_unitType']['values']
            candidates = [units[str(i)] for i in range(1, data['lv_units'] + 1)
                          if env.rules.unit_filters.biological_nonhero_nonspecial[units[str(i)]]]
            for _ in range(2 if golden(env.state.board[slot]) else 1):
                if candidates:
                    award(env, (slot,), ((candidates[env.rng.randint(1, len(candidates)) - 1], 1),))


def storm_heroes(env, slot, event):
    if event.kind is EventKind.SELF_UPGRADE:
        kinds = ('XelNagaConstruct2', 'AlarakChampion', 'HotSLeviathan', 'Malash', 'FenixClolarionCarrier')
        award(env, (slot,), ((kinds[env.rng.randint(0, 4)], 1),))


def one_push(env, slot, event):
    if event.kind is EventKind.ROUND_END:
        targets = live_slots(env, 2)
        if targets:
            target = max(targets, key=lambda i: powered(env, i))
            grant_units(env, target, 'ImmortalShakuras', 4 if golden(env.state.board[slot]) else 2)


def rampage(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.SPAWN_ANY:
        change_units(env, slot, 'Pygalisk', 'Ultralisk2', 2 if golden(card) else 1)
    elif event.kind is EventKind.ROUND_END:
        hatch(env, slot, (('Pygalisk', 2 if golden(card) else 1),))


def arrogant(env, slot, event):
    if event.kind is EventKind.ROUND_END and all(env.state.board[1:]):
        env.state.player['gv_特殊消息被占用'] = True
        warp(env, (('TempestPurifier', 2 if golden(env.state.board[slot]) else 1),))


def indecision(env, slot, event):
    if event.kind is EventKind.ENTER_PRE and env.state.board[event.subject].race != 1:
        award(env, (slot,), (('Ravager2', 2 if golden(env.state.board[slot]) else 1),))
    elif event.kind is EventKind.TAVERN_UPGRADE:
        remove_card(env, slot)


def steadfast(env, slot, event):
    if event.kind is EventKind.ROUND_END:
        if aura(env, (132,)) == slot:
            award(env, (slot,), (('TechLab', 2),))
        if lab_count(env) >= 6:
            award(env, (slot,), (('ThorAP2', 2),))
        if lab_count(env) >= 12:
            if sum(u.type == 'ThorAP2' for u in env.state.board[slot].units) >= 3:
                remove_unit(env, slot, 'ThorAP2', 3)
                award(env, (slot,), (('OdinMK2', 1),))


def gene_mutation(env, slot, event):
    if event.kind is EventKind.SELF_ENTER:
        for target in adjacent(env, slot):
            for _ in range(4 if golden(env.state.board[slot]) else 2):
                candidates = [u.type for u in env.state.board[target].units
                              if env.rules.unit_filters.biological_nonhero_nonspecial[u.type]]
                if candidates:
                    low = min(candidates, key=env.rules.unit_value)
                    high = max(candidates, key=env.rules.unit_value)
                    change_units(env, target, low, high, 1, phantoms=False)


def void_reinforcements(env, slot, event):
    if event.kind is EventKind.SELF_ENTER and env.state.player['gv_玩家的瓦斯数'] >= 1:
        from .upgrades import add, draw_options
        env.change_gas(-1)
        add(env, slot, env.rng.randint(*env.rules.generated['random_upgrade_bounds']))
    elif event.kind is EventKind.ROUND_END:
        targets = live_slots(env)
        target = max(targets, key=lambda i: env.state.board[i].power(
            env.rules, (), env.state.positions['gv_献祭卡牌额外资源'][i]))
        take_cards(env, target, (slot,))


def imperial_suicide(env, slot, event):
    card = env.state.board[slot]
    if event.kind is EventKind.RAPID_SELF:
        award(env, (slot,), (('NovaSword', 4 if golden(card) else 2),))
    elif event.kind is EventKind.MISSION_ANY:
        award(env, (slot,), (('NovaSword', 2 if golden(card) else 1),))
    elif event.kind is EventKind.ROUND_END and psionic_active(env, slot):
        change_addon(env, slot)


def probe(env, slot, event):
    if event.kind is EventKind.TRIPLE_ANY and not env.state.player['gv_探机彩蛋'] and golden(env.state.board[slot]):
        change_units(env, slot, 'Probe', 'Probe2', phantoms=False)
        env.state.player['gv_探机彩蛋'] = True


def nuke(env, slot, event):
    if event.kind is EventKind.ROUND_START:
        remove_card(env, slot)


def clear_left(env, slot, event):
    if event.kind in (EventKind.SELF_ENTER, EventKind.SELF_SELL_POST):
        for target in adjacent(env, slot, right=False):
            env.state.board[target].units = []


def stargate(env, slot, event):
    if event.kind is EventKind.ROUND_END:
        exchange(env, slot, 'Interceptor', 'Carrier2', 8)


def outlaws(env, slot, event):
    # Tychus aura modifies that commander's skill; blank hero has no such skill.
    pass


def greedy(env, slot, event):
    if event.kind is EventKind.SELF_SELL_PRE:
        from .state import ChoiceOption
        from .targets import metadata_name
        env.state.player['gv_贪得无厌触发次数'] += 1
        env.state.player['gv_玩家已选择的卡牌'] = 0
        tier = 4 if golden(event.card) else 2
        env.pool.prepare_discover(env.rng, minimum=tier, maximum=tier)
        choice = env._new_choice('Param/Value/6FD00FE7')
        choice.purpose = 'greedy'
        choice.callback = metadata_name('gt_响应奖励选项触发器_贪得无厌_Func')
        options = [env.pool.take_discover(i) for i in range(1, 6)]
        choice.options = tuple(ChoiceOption(2, value, boolean=True) for value in options if value > 0)


def scorched_earth(env, slot, event):
    if event.kind is EventKind.SELF_SELL_POST:
        from .state import ChoiceOption
        labels = env.rules.generated['sale_choices']['128_gold' if golden(event.card) else '128']
        env.state.player['gv_玩家已选择的卡牌'] = 0
        choice = env._new_choice('Param/Value/A2926EBE', linked=slot)
        choice.callback = labels['callback']
        choice.purpose = 'scorched_earth'
        choice.options = tuple(ChoiceOption(**dict(row)) for row in labels['rows'])


HANDWRITTEN = {128: scorched_earth, 110: shadow_shield, 115: mining, 117: imperial_elite, 118: death_grip,
               119: clear_rifts, 122: iron_army, 123: endless_swarm, 124: copy_center,
               125: storm_heroes, 126: one_push, 127: greedy, 129: rampage, 130: arrogant,
               131: indecision, 132: steadfast, 133: gene_mutation,
               134: void_reinforcements, 135: imperial_suicide, 151: outlaws,
               153: stargate, 162: probe, 163: nuke, 169: clear_left}
