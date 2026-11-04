"""Handwritten operating behavior of the forty initialized upgrade definitions.

Combat-only buffs are retained and scored but do not simulate combat. Buff IDs
and upgrade-definition IDs differ; cards store definition IDs, just as v6 does.
"""
from .state import ChoiceOption, Unit


def eligible(env, card, upgrade):
    definition = env.rules.upgrades[str(upgrade)]
    return not (definition['lv_不可叠加'] and any(
        env.rules.upgrades[str(value)]['lv_升级BUFF'] == definition['lv_升级BUFF']
        for value in card.upgrades))


def draw_options(env, slot):
    card, data = env.state.board[slot], env.rules.economy
    pools = {int(kind):[value for value in range(bounds[0], bounds[1] + 1)
                       if value not in card.upgrades]
             for kind, bounds in data['upgrade_ranges'].items()}
    common = data['common']
    kind = card.race if card.race in (0, 1, 2) else {
        2:data['primal'], 4:data['amon'], 3:data['dark'], 5:data['ued']}.get(card.subtype, common)

    def draw(pool_kind):
        values = pools[pool_kind] or pools[common]
        if not values:
            raise ValueError('Empty common upgrade pool')
        index = env.rng.randint(1, len(values)) - 1
        result = values[index]
        values[index] = values[-1]
        values.pop()
        return result

    # The source draws displayed positions 4,3,2,1, in that order.
    categories = ([kind, kind, kind, common] if not card.upgrades and kind == data['primal']
                  else [kind, kind, common, common] if not card.upgrades
                  else [kind, common, common, common])
    values = [draw(category) for category in categories][::-1]
    return tuple(ChoiceOption(4, value, card.instance_id, True) for value in values)


def sacrifice(env, slot):
    card, positions = env.state.board[slot], env.state.positions
    metadata = env.rules.economy['units']
    highest, highest_value = None, 0.
    # SC2 keeps the three resource costs separate when choosing the survivor.
    for i, unit in enumerate(card.units):
        value = (env.rules.units[unit.type]['minerals'] + env.rules.units[unit.type]['gas']
                 + metadata[unit.type]['terrazine'])
        if unit.type != 'Medivac' and value > highest_value:
            highest, highest_value = i, value
    # Empty/zero-cost-only cards have no eligible survivor to sacrifice into.
    if highest is None:
        return
    resources, life = 0., 0.
    for i, unit in enumerate(card.units):
        if i == highest or metadata[unit.type]['special']:
            continue
        maximum = metadata[unit.type]['life_max']
        if maximum is None:
            raise ValueError('Missing inherited LifeMax: ' + unit.type)
        if not unit.phantom:
            resources += env.rules.units[unit.type]['minerals'] + env.rules.units[unit.type]['gas']
        life += (maximum + metadata[unit.type]['shields_max']) * (0. if unit.phantom else 1.5)
    if life <= 0:
        return
    # The source replaces only the type at slot 1, retaining slot 1's phantom flag.
    card.units = [Unit(card.units[highest].type, card.units[0].phantom)]
    old_resources = positions['gv_献祭卡牌额外资源'][slot]
    if old_resources == 0:
        positions['gv_献祭卡牌额外资源'][slot] = resources
        positions['gv_献祭生命值'][slot] = life
    else:
        old_life = positions['gv_献祭生命值'][slot]
        positions['gv_献祭卡牌额外资源'][slot] = 500000. if old_resources > 500000. else old_resources + resources
        positions['gv_献祭生命值'][slot] = 500000. if old_life > 500000. else old_life + life


def add(env, slot, upgrade, trigger_self=True):
    from .events import Event, EventKind, grant_units
    card = env.state.board[slot]
    if not upgrade or len(card.upgrades) >= env.state.player['gv_卡牌的升级数量的当前上限']:
        return False
    if not eligible(env, card, upgrade):
        return False
    env.rules.upgrades[str(upgrade)]
    card.upgrades.append(upgrade)
    env.state.upgrade_counts[upgrade] += 1
    with env.auxiliary_state():
        if upgrade == 1:
            sacrifice(env, slot)
        elif upgrade == 15:
            grant_units(env, slot, 'Pylon', 3)
            grant_units(env, slot, 'HighTemplar', 1)
        elif upgrade == 25:
            card.gold, card.identity = True, 5
            card.behavior = 'miner'
            card.effect_text = env.rules.economy['miner_effect_text']
            card.war_pig_warps = 0
            card.dark_container = False
        elif upgrade == 26:
            for _ in range(env.state.player['gv_玩家的酒馆等级'] + 3):
                grant_units(env, slot, 'RavenRepairDrone', 1)
        elif upgrade == 38:
            for _ in range(max(0, 5 - sum(unit.type == 'MatriarchDNAPickup' and not unit.phantom for unit in card.units))):
                grant_units(env, slot, 'MatriarchDNAPickup', 1)
    # All other initialized definitions have only combat behavior.
    if trigger_self:
        env.state.player['gv_玩家上一次添加的卡牌升级'] = upgrade
        env.events.emit(Event(EventKind.SELF_UPGRADE, slot), slots=(slot,))
    return True


def sale_self(env, slot, removed):
    from .events import grant_units
    for upgrade in removed.upgrades:
        if upgrade != 15 or env.state.player['gv_玩家的瓦斯数'] < 1:
            continue
        targets = [i for i, card in enumerate(env.state.board) if card and card.race == 2]
        if not targets:
            continue  # Keep warp_empty_receiver_v1: consume neither RNG nor gas.
        target = targets[env.rng.randint(1, len(targets)) - 1]
        add(env, target, 15)
        keep = []
        for unit in removed.units:
            if env.rules.unit_filters.biological_nonspecial[unit.type]:
                grant_units(env, target, unit.type, 1)  # Transferred phantoms become real.
            else:
                keep.append(unit)
        removed.units = keep
        env.change_gas(-1)


def sale_any(env, removed):
    from .events import grant_units
    if removed.race != 3:
        return
    for slot in range(1, 8):
        card = env.state.board[slot]
        if card:
            for upgrade in card.upgrades:
                if upgrade == 38:
                    grant_units(env, slot, 'PrimalMutalisk', 1)
