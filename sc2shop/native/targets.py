"""Explicit target effects and their ordinary Python completion callbacks."""
from .events import EventKind
from .mechanics import adjacent, gain_shadow, golden, live_slots, project, remove_card, take_cards
from .state import ChoiceOption, TargetKind, TargetRequest


def metadata_name(name):
    """Legacy observation identifier; this value is never executed."""
    return ''.join(char if char.isascii() else char.encode('utf8').hex().upper() for char in name)


def charged_crystal(env, slot, event):
    if event.kind is EventKind.SELF_ENTER:
        gold = golden(env.state.board[slot])
        trigger = 'gt_应用效果相位改造{}_Func'.format(2 if gold else 1)
        env._start_target(TargetRequest(slot, TargetKind.REMOVE_UPGRADE, metadata_name(trigger), gold))


def kidnap(env, slot, event):
    if event.kind is EventKind.SELF_SELL_PRE:
        env._start_target(TargetRequest(slot, TargetKind.SWAP_ON_SALE, metadata_name('gt_应用效果绑架牵引_Func')))


def shadow_temple(env, slot, event):
    if event.kind is EventKind.SELF_ENTER:
        env._start_target(TargetRequest(slot, TargetKind.SPREAD_SHADOW, metadata_name('gt_应用效果暗影圣堂扩散涂黑_Func')))


def narud(env, slot, event):
    if event.kind is EventKind.SELF_ENTER:
        env._start_target(TargetRequest(slot, TargetKind.NARUD, metadata_name('gt_应用效果纳鲁德_Func')))


def shadow_fusion(env, slot, event):
    if event.kind is EventKind.SELF_ENTER:
        env._start_target(TargetRequest(slot, TargetKind.SHADOW_FUSION, metadata_name('gt_应用效果暗影融合_Func')))


def eligible(env, request, slot):
    card = env.state.board[slot]
    if request.kind is TargetKind.HATCHERY_SALE:
        from .map_ai13 import hatch_candidates
        return bool(hatch_candidates(env, card))
    if request.kind is TargetKind.REMOVE_UPGRADE:
        return bool(card.upgrades)
    if request.kind is TargetKind.SPREAD_SHADOW:
        return card.unit_type3
    if request.kind is TargetKind.NARUD:
        return card.template_id > 0 and 1 <= card.tier <= 5 and card.template_id not in env.state.narud_destroyed
    if request.kind is TargetKind.MOBILIZE_MINER:
        return card.tier <= 5
    if request.kind is TargetKind.MOBILIZE_TRANSFER:
        return card.template_id != -1
    if request.kind in (TargetKind.NAGITO_FIRST, TargetKind.NAGITO_SECOND):
        if card.gold or card.identity == 8:
            return False
        if request.kind is TargetKind.NAGITO_SECOND:
            first = env.state.nagito_first
            return slot != first and (not first or card.race != env.state.board[first].race)
    return True


def finish(env, request, slot):
    card = env.state.board[slot]
    if request.kind is TargetKind.HATCHERY_SALE:
        from .map_ai13 import hatch_candidates
        from .mechanics import hatch
        from .production import remove_unit
        units = []
        for _ in range(2 if request.gold else 1):
            candidates = hatch_candidates(env, card)
            if candidates:
                kind = max(candidates, key=env.rules.unit_value)
                remove_unit(env, slot, kind)
                units.append((kind, 1))
        if units:
            hatch(env, slot, units)
    elif request.kind is TargetKind.REMOVE_UPGRADE:
        choice = env._new_choice('Param/Value/95A6D052' if request.gold else 'Param/Value/14E31782', linked=slot)
        choice.purpose = 'remove_upgrade_gold' if request.gold else 'remove_upgrade'
        choice.callback = metadata_name('gt_响应奖励触发器_相位改造{}_Func'.format(2 if request.gold else ''))
        affected_slot = env.state.player['gv_要添加效果的目标卡牌索引']
        affected = env.state.board[affected_slot].instance_id if affected_slot and env.state.board[affected_slot] else 0
        choice.options = tuple(ChoiceOption(3, value, affected=affected) for value in card.upgrades)
        env.state.choices.remove(choice)
        env.state.choices.insert(0, choice)
    elif request.kind is TargetKind.SWAP_ON_SALE:
        origin = request.origin
        env.state.board[origin], env.state.board[slot] = env.state.board[slot], env.state.board[origin]
        for target in (origin, slot):
            if env.state.board[target]:
                env.state.board[target].location = target
                env.state.board[target].units2 = False
        for name in ('gv_献祭卡牌额外资源', 'gv_献祭生命值'):
            positions = env.state.positions[name]
            positions[origin], positions[slot] = positions[slot], positions[origin]
    elif request.kind is TargetKind.SPREAD_SHADOW:
        card.unit_type3 = False
        for receiver in adjacent(env, slot):
            project(env, receiver)
    elif request.kind is TargetKind.SHADOW_FUSION:
        if card.unit_type3:
            gain_shadow(env, slot)
        else:
            project(env, slot)
        take_cards(env, slot, (request.origin,))
    elif request.kind is TargetKind.NARUD:
        template, race, tier = card.template_id, card.race, card.tier
        remove_card(env, slot)
        candidates = []
        for index, target in env.rules.templates.items():
            if (target.tier == tier and target.race == race and index != template
                    and env.pool.remaining[index] >= 1 and target.identity != 2 and target.pack not in (2, 3)):
                candidates.append(index)
                pick = env.rng.randint(1, len(candidates)) - 1
                candidates[-1], candidates[pick] = candidates[pick], candidates[-1]
        env.state.random_candidates = candidates
        if candidates:
            choice = env._new_choice('Param/Value/E63FBC0B')
            choice.options = tuple(ChoiceOption(1, env.pool.take_template(value), affected=1) for value in candidates[:3])
            if choice.id:
                env.state.choices.remove(choice)
                env.state.choices.insert(0, choice)
        env.state.narud_destroyed.add(template)
    elif request.kind is TargetKind.MOBILIZE_MINER:
        from .upgrades import add
        add(env, slot, 25)
        if not request.gold:
            env.change_gas(-2)
    elif request.kind is TargetKind.MOBILIZE_TRANSFER:
        from .events import grant_units
        for index, kind in enumerate(env.state.mobilized_units):
            phantom = card.units[index].phantom if index < len(card.units) else False
            grant_units(env, slot, kind, 1, phantom)
    elif request.kind is TargetKind.NAGITO_FIRST:
        env.state.nagito_first = slot
        env.state.player['gv_狛枝凪斗效果第1次应用卡索引'] = slot
        env._start_target(TargetRequest(request.origin, TargetKind.NAGITO_SECOND,
                          metadata_name('gt_应用效果融合_Func')))
    elif request.kind is TargetKind.NAGITO_SECOND:
        from .fusion import combine
        take_cards(env, env.state.nagito_first, (request.origin,))
        combine(env, slot, env.state.nagito_first)
    else:
        raise ValueError('Unknown handwritten target completion')


def nagito(env, slot, event):
    if event.kind is EventKind.SELF_ENTER:
        env.state.player['gv_狛枝凪斗卡牌索引'] = slot
        env.state.player['gv_狛枝凪斗效果第1次应用卡索引'] = 0
        env.state.nagito_first = 0
        env._start_target(TargetRequest(slot, TargetKind.NAGITO_FIRST, metadata_name('gt_应用效果狛枝凪斗选择_Func')))


HANDWRITTEN = {70: charged_crystal, 72: kidnap, 89: nagito, 111: shadow_temple, 112: narud, 113: shadow_fusion}
