"""Direct Python choices, card variants, and their event listeners."""
from dataclasses import replace

from .events import EventKind, grant_units
from .mechanics import (adjacent, award, change_units, golden, live_slots,
                        mass_cycles, remove_card, spawn, warp, warp_target)
from .production import change_addon, remove_unit
from .state import CardRules, ChoiceOption, TargetKind, TargetRequest
from .targets import metadata_name


TITLES = {86:'Param/Value/2C4A4C2E', 137:'Param/Value/71B9A6FC',
          140:'Param/Value/6B6D8D16', 143:'Param/Value/9A9E8B64', 146:'Param/Value/12D45B01'}


def menu(env, slot, template, gold=False, second=None):
    if second is None:
        labels = env.rules.generated['choice_labels'][str(template) + ('_gold' if gold else '')]
        title = ('Param/Value/B480057D' if gold and template == 86 else
                 'Param/Value/A0099451' if gold and template == 146 else TITLES[template])
    else:
        labels = env.rules.generated['council_second_labels'][str(second)]
        title = 'Param/Value/DA2DA176'
    env.state.player['gv_玩家已选择的卡牌'] = 0
    choice = env._new_choice(title, linked=slot)
    choice.purpose = 'card_variant'
    choice.role_template = template
    choice.callback = labels['callback']
    choice.options = tuple(ChoiceOption(**dict(row)) for row in labels['rows'])
    return choice


def random_elites(env, targets, count, attribute=None):
    variants = {row['lv_原类型']:row['lv_精英变种']
                for row in env.rules.static_arrays['gv_精英单位类型']['values'].values()}
    for _ in range(count):
        cards, units = [], {}
        for target in targets:
            candidates = [u.type for u in env.state.board[target].units if not u.phantom
                          and u.type in variants and (attribute is None or env.rules.units[u.type]['attributes'][attribute])]
            if candidates:
                cards.append(target)
                units[target] = candidates
        if not cards:
            break
        target = cards[env.rng.randint(1, len(cards)) - 1]
        candidates = units[target]
        kind = candidates[env.rng.randint(1, len(candidates)) - 1]
        change_units(env, target, kind, variants[kind], phantoms=False)


def complete(env, choice, option):
    slot = choice.linked
    if env.state.board[slot] is not None:
        return _complete(env, choice, option)
    card = env.state.retired_cards.get(slot)
    if card is None:
        raise ValueError('Missing retired origin for pending choice')
    # A retained card has template zero: it cannot become a live listener,
    # target, or scoring entry while its pending callback updates the slot.
    env.state.board[slot] = card
    try:
        return _complete(env, choice, option)
    finally:
        env.state.retired_cards[slot] = env.state.board[slot]
        env.state.board[slot] = None


def _complete(env, choice, option):
    slot = choice.linked
    card = env.state.board[slot]
    if card is None:
        return
    template, value = choice.role_template, option.value
    if template == 137:
        if value == 1 and env.state.player['gv_玩家的晶体矿数'] >= 1:
            env.change_minerals(-1)
            for target in live_slots(env):
                if target == slot:
                    continue
                units = [u for u in env.state.board[target].units
                         if env.rules.unit_filters.nonhero_nonspecial[u.type]][:6 if option.value_string == 'dd' else 3]
                for unit in units:
                    grant_units(env, slot, unit.type, 1, unit.phantom)
                for unit in units:
                    remove_unit(env, target, unit.type)
        elif value == 2 and (option.value_string == 'dd' or env.state.player['gv_玩家的瓦斯数'] >= 2):
            env._start_target(TargetRequest(slot, TargetKind.MOBILIZE_MINER,
                             metadata_name('gt_应用效果_战争动员_Func'), option.value_string == 'dd'))
        return
    # Galaxy callbacks retain the original slot, not the entering instance.
    # These callbacks overwrite its entire specialString, including fusion
    # effects. Council's second (dd) choice instead appends to that string.
    if template in (86, 140, 143) or template == 146 and (
            not value or option.value_string == 'd'):
        choice.role_index = 0
        card.rules = (CardRules(template),)
    # This callback reads lv_evolved directly, including fused identity-8 cards.
    selection = 3 if template == 86 and card.gold else value
    if template in (86, 140) or template == 146 and value:
        env.state.player['gv_刚才卡牌单位变更_ui用'] = True
    if template == 146:
        env.state.player['gv_多次抉择变量'] += 1 if value else 0
        if value:
            if option.value_string == 'd':
                card.rules = tuple(replace(r, variant=(value,)) if i == choice.role_index else r for i,r in enumerate(card.rules))
                card.effect_text = env.rules.generated['replacement_display_text']['146_' + str(value)]
            else:
                if (card.rules and card.rules[-1].template == 146
                        and value not in card.rules[-1].variant
                        and len(card.rules[-1].variant) < 4):
                    card.rules = card.rules[:-1] + (replace(card.rules[-1], variant=card.rules[-1].variant + (value,)),)
                else:
                    card.rules += (CardRules(146, (value,)),)
                choice.role_index = len(card.rules) - 1
                card.effect_text += env.rules.generated['replacement_display_text']['146_' + str(value)]
            grant_units(env, slot, ('ArtanisVoid', 'VorazunChampion', 'FenixChampion', 'AlarakChampion')[value - 1], 1)
            if env.state.player['gv_多次抉择变量'] < 2:
                second = menu(env, slot, 146, second=value)
                second.role_index = choice.role_index
        else:
            card.rules = tuple(replace(r, variant=(1,2,3,4)) if i == choice.role_index else r for i,r in enumerate(card.rules))
            card.effect_text = env.rules.generated['replacement_display_text']['146_0']
        return
    card.rules = tuple(replace(r, variant=(selection,)) if i == choice.role_index else r for i,r in enumerate(card.rules))
    card.effect_text = env.rules.generated['replacement_display_text'][str(template) + '_' + str(selection)]
    if template == 86:
        card.race = (0, 2, 3)[selection - 1]
        if selection in (2,3):
            for kind in ('ZeratulVoidAiur01', 'FenixChampion', 'Pylon', 'VoidPylon'):
                grant_units(env, slot, kind, 1)
            remove_unit(env, slot, 'RaynorCommando', 1)
        if selection in (1,3):
            for kind in ('TychusChaingun', 'Swann', 'Stetmann', 'Reactor'):
                grant_units(env, slot, kind, 1)
            remove_unit(env, slot, 'ArtanisVoid', 1)
    elif template == 140:
        grant_units(env, slot, 'EliteBanshee' if value == 1 else 'Spectre', 4)
        remove_unit(env, slot, 'Tosh' if value == 1 else 'Nova', -1)


def war_brothers(env, slot, event):
    role = env.events.active_role
    if not role.variant:
        if event.kind is EventKind.SELF_ENTER:
            menu(env, slot, 86, golden(env.state.board[slot]))
        return
    if event.kind is EventKind.ROUND_END:
        mode = role.variant[0]
        if mode == 3:
            env.state.war_brothers = [True, True]
        else:
            race = 2 if mode == 1 else 0
            enough = len(live_slots(env, race)) >= 3
            modes = {r.variant[0] for i in live_slots(env) for r in env.state.board[i].rules
                     if r.template == 86 and r.variant and env.state.board[i].behavior == 'template'}
            env.state.war_brothers = [enough and 1 in modes, enough and 2 in modes]


def new_folsom(env, slot, event):
    role, card = env.events.active_role, env.state.board[slot]
    if not role.variant:
        if event.kind is EventKind.SELF_ENTER:
            menu(env, slot, 140, golden(card))
        return
    mode, count = role.variant[0], 2 if golden(card) else 1
    if event.kind is EventKind.RAPID_SELF:
        award(env, (slot,), ((('EliteBanshee' if mode == 1 else 'Spectre'), 2 * count),))
    elif event.kind is EventKind.RAPID_ANY:
        if mode == 1:
            random_elites(env, live_slots(env), 2 * count, 'Mechanical')
        else:
            start = env.rng.randint(1, 7)
            remaining = 2 * count
            for index in range(7):
                target = (start + index - 1) % 7 + 1
                if not env.state.board[target]:
                    continue
                found = sum(u.type == 'WarPig' for u in env.state.board[target].units)
                for _ in range(min(remaining, found)):
                    grant_units(env, target, 'Spectre', 1)
                    remove_unit(env, target, 'WarPig', 1)
                    remaining -= 1
                if not remaining:
                    break
    elif event.kind is EventKind.ROUND_END and env.state.player['gv_玩家的晶体矿数'] >= 1:
        env.change_minerals(-1)
        change_addon(env, slot)


def niadra(env, slot, event):
    role, card = env.events.active_role, env.state.board[slot]
    if not role.variant:
        if event.kind is EventKind.SELF_ENTER:
            menu(env, slot, 143, golden(card))
        return
    if event.kind is not EventKind.ROUND_END:
        return
    if role.variant[0] == 1:
        targets = [i for i in live_slots(env) if env.state.board[i].race in (2,4)]
        if targets:
            target = targets[0]
            other = env.state.board[target]
            value = sum(env.rules.unit_value(u.type) for u in other.units if not u.phantom)
            value += env.state.positions['gv_献祭卡牌额外资源'][target]
            units = [u.type for u in other.units if env.rules.unit_filters.nonspecial[u.type]]
            amount = min(int(value // (150 if golden(card) else 250)), len(units) * (2 if golden(card) else 1))
            for kind in units:
                remove_unit(env, target, kind)
            if amount:
                from .mechanics import spawn_callback
                spawn_callback(env,(('HunterKiller',amount),),slot)
    else:
        award(env, (slot,), (('GiantYeti', 2 if golden(card) else 1),))
        targets = [i for i in live_slots(env) if env.state.board[i].race in (1,4)]
        random_elites(env, targets, len(targets) * (4 if golden(card) else 2), 'Biological')


def first_council(env, mode):
    return next((i for i in live_slots(env) if any(r.template == 146 and mode in r.variant
                                                for r in env.state.board[i].rules)), 0)


def council(env, slot, event):
    role, card = env.events.active_role, env.state.board[slot]
    if not role.variant:
        if event.kind is EventKind.SELF_ENTER:
            env.state.player['gv_多次抉择变量'] = 0
            menu(env, slot, 146, golden(card))
            if not golden(card):
                card.effect_text = ''
        return
    for mode in role.variant:
        if mode == 1 and event.kind is EventKind.ROUND_END:
            for _ in mass_cycles(env, slot, 7):
                count = 4 if golden(card) else 2
                warp(env, (('ZealotAiur', count), ('DragoonElite', count)))
        elif mode == 2 and event.kind is EventKind.WARP_ANY and first_council(env, 2) == slot:
            award(env, (slot,), (('Oracle', 1),))
        elif mode == 3 and event.kind is EventKind.SELL_PRE and event.card.race == 2 and first_council(env, 3) == slot:
            from .protoss import finish_warp
            queued = [(target, 'ZealotPurifier') for _ in range(2) for target in warp_target(env)]
            finish_warp(env, queued, slot)
            random_elites(env, live_slots(env), 2)
        elif mode == 4 and event.kind is EventKind.ROUND_END and first_council(env, 4) == slot:
            for target in live_slots(env, 2):
                if len(card.units) >= 200:
                    break
                candidates = [u.type for u in env.state.board[target].units
                              if env.rules.unit_filters.nonhero_nonspecial[u.type]]
                if candidates:
                    # Locked simulator's helper keeps replacing a non-null
                    # result: it returns the last eligible unit, not a minimum.
                    # Preserve it here; the discrepancy is recorded separately.
                    kind = candidates[-1]
                    if env.rules.unit_value(kind) <= 250:
                        remove_unit(env, target, kind)
                        award(env, (slot,), (('HighTemplarTaldarim', 1),))


def mobilization(env, slot, event):
    if event.kind is EventKind.SELF_ENTER:
        menu(env, slot, 137, golden(env.state.board[slot]))
    elif event.kind is EventKind.SELF_SELL_PRE:
        env.state.mobilized_units = [u.type for u in event.card.units if env.rules.unit_filters.nonspecial[u.type]]
        env.state.player['gv_战争动员单位数量记录'] = len(env.state.mobilized_units)
        event.card.units = []
        env._start_target(TargetRequest(slot, TargetKind.MOBILIZE_TRANSFER,
                          metadata_name('gt_应用效果_战争动员出售_Func')))


def auxiliary_card(env, slot, event):
    # Auxiliary cards apply through the existing-card deployment operation.
    pass


HANDWRITTEN = {86: war_brothers, 137: mobilization, 140: new_folsom,
               143: niadra, 146: council, 154: auxiliary_card, 155: auxiliary_card,
               158: auxiliary_card, 159: auxiliary_card}
