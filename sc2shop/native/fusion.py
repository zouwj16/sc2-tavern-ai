"""Nagito's explicitly composed card rules, never concatenated executable text."""
from .events import grant_units
from .mechanics import remove_card
from .upgrades import eligible, sacrifice


def combine(env, source, target):
    card, consumed = env.state.board[target], env.state.board[source]
    env.state.next_board_id += 1
    card.instance_id = env.state.next_board_id
    env.state.player['gv_玩家的上一个新场上卡牌当时的位置'] = target
    env.state.player['gv_刚才卡牌单位变更_ui用'] = True
    with env.auxiliary_state():
        env.state.positions['gv_StopAnyPylonEffect'][target] = True
        if card.gold or consumed.gold or card.race == consumed.race:
            return
        card.units2, card.gold = True, True
        card.evolved3 |= consumed.evolved3
        card.sale_protected |= consumed.sale_protected
        card.name += env.rules.generated['fusion_separator'] + consumed.name
        card.tier = max(card.tier, consumed.tier)
        card.effect_text += consumed.effect_text  # Observation/display only.
        card.rules += consumed.rules
        card.war_pig_warps += consumed.war_pig_warps
        card.dark_container |= consumed.dark_container
        card.identity, card.subtype = 8, 0
        card.custom = [0] * 21
        card.custom5 = card.custom6 = 0
        for name in ('custom2', 'custom3', 'custom4'):
            setattr(card, name, getattr(card, name) + getattr(consumed, name))
        for name in ('gv_献祭卡牌额外资源', 'gv_献祭生命值'):
            env.state.positions[name][target] += env.state.positions[name][source]
        card.unit_type3 |= consumed.unit_type3
        for unit in tuple(consumed.units):
            grant_units(env, target, unit.type, 1, unit.phantom)
        for upgrade in consumed.upgrades:
            if len(card.upgrades) < env.state.player['gv_卡牌的升级数量的当前上限'] and eligible(env, card, upgrade):
                card.upgrades.append(upgrade)
        if consumed.race != 3 and card.race != 3:
            card.race = 3
        elif card.race == 3:
            card.race = consumed.race
        remove_card(env, source)
        if 1 in card.upgrades:
            sacrifice(env, target)
        card.units2 = False
