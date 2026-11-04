"""Direct champion-pack economy effects; no combat or other-player dispatch."""
from .events import EventKind, grant_units
from .mechanics import adjacent, aura, award, change_units, deployment_moves, golden, hatch, live_slots, remove_card, spawn, take_cards, spawn_callback
from .upgrades import add


def value(env, slot):
    card = env.state.board[slot]
    return card.power(env.rules, (), env.state.positions['gv_献祭卡牌额外资源'][slot])


def unmerged_kerrigan(env, card):
    return bool(card and card.template_id == 76
                and card.subtype != env.rules.generated['queen']['subtype'])


def kerrigan_deployment_slots(env, slots):
    if not any(unmerged_kerrigan(env, card) for card in env.state.board[1:]):
        return slots
    if all(env.state.board[1:]):
        # A queued deployment can become full while a multi-card reward is
        # still resolving. _deploy already consumes this pending card without
        # entering it and clears the selector. Keep one original resolution
        # button; there is no placement or adjacency decision in this case.
        return slots[:1]
    result = []
    for slot in slots:
        board = env.state.board[:]
        for source, target in deployment_moves(board, slot):
            board[target], board[source] = board[source], None
        if any(unmerged_kerrigan(env, board[i]) for i in (slot - 1, slot + 1) if 1 <= i <= 7):
            result.append(slot)
    return result


def kerrigan(env, slot, event):
    if event.kind is not EventKind.SELF_ENTER:
        return
    card = env.state.board[slot]
    for target in adjacent(env, slot):
        receiver = env.state.board[target]
        if unmerged_kerrigan(env, receiver):
            for unit in receiver.units:
                if unit.type == 'KerriganGhostLab':
                    unit.type = 'KerriganChar'
            receiver.instance_id = card.instance_id
            remove_card(env, slot)
            receiver.name = env.rules.generated['queen']['name']
            receiver.tier = 12
            receiver.effect_text = env.rules.generated['queen']['effect_text']
            receiver.subtype = env.rules.generated['queen']['subtype']
            receiver.behavior = 'queen'
            return
    for target in adjacent(env, slot, right=False):
        receiver = env.state.board[target]
        if receiver.subtype != env.rules.generated['queen']['subtype']:
            life = env.state.positions['gv_献祭生命值'][target]
            for unit in tuple(receiver.units):
                grant_units(env, slot, unit.type, 1, unit.phantom)
            remove_card(env, target)
            env.state.positions['gv_献祭生命值'][slot] += life
    add(env, slot, 1)


def breakfast(env, slot, event):
    if event.kind is EventKind.SELF_ENTER:
        candidates = []
        for index, template in env.rules.templates.items():
            if template.identity == 0 and index != 93 and index not in env.banned_cards:
                candidates.append(index)
                position = env.rng.randint(1, len(candidates)) - 1
                candidates[-1], candidates[position] = candidates[position], candidates[-1]
        env.state.random_candidates = candidates
        if candidates:
            env.state.player['gv_与有荣焉抽出卡牌'] = candidates[0]
            env._receive_card(candidates[0])
        remove_card(env, slot)


def random_upgrades(env, slot, event):
    if event.kind is EventKind.SELF_ENTER:
        for target in [slot] + adjacent(env, slot):
            add(env, target, env.rng.randint(*env.rules.generated['random_upgrade_bounds']))


def xiaoming(env, slot, event):
    if event.kind is EventKind.SELF_ENTER:
        add(env, slot, 16)
        for target in adjacent(env, slot, right=False):
            receiver = env.state.board[target]
            if 1 <= receiver.tier <= 6:
                env._receive_card(receiver.template_id)
        # The map resolves UbauCards' adjacent receiver again after RunTrigger.
        # Receiving a third copy with a full reserve can merge away the left
        # card; do not retain that stale slot or redirect to a distant gold card.
        for target in adjacent(env, slot, right=False):
            take_cards(env, target, (slot,))


def cloud(env, slot, event):
    if event.kind is EventKind.SELF_ENTER:
        highest = sorted((value(env, i) for i in live_slots(env)), reverse=True)
        third = highest[2] if len(highest) >= 3 else 0
        while value(env, slot) <= third:
            probability = env.rng.uniform(0, 100)
            kinds = ('HammerSecurity', 'MengskVikingFighter', 'MengskSiegeTank', 'MengskThor2', 'MengskBC2', 'GhostRG')
            kind = kinds[0]
            for i, bound in enumerate((17., 16.6, 16.6, 16.6, 16.6, 16.6)):
                if probability <= bound:
                    kind = kinds[i]
                    break
                probability -= bound
            award(env, (slot,), ((kind, 1),))


def departing_juice(env, slot, event):
    if event.kind is EventKind.ROUND_START:
        card = env.state.board[slot]
        units = tuple((u.type, 1) for u in card.units if env.rules.unit_filters.nonspecial[u.type])
        remove_card(env, slot)
        spawn_callback(env, units, slot)


def wind(env, slot, event):
    if event.kind is EventKind.ROUND_END:
        card = env.state.board[slot]
        for target in live_slots(env):
            candidates = [u for u in env.state.board[target].units
                          if env.rules.unit_filters.nonhero_nonspecial[u.type]]
            if candidates:
                unit = max(candidates, key=lambda u: env.rules.unit_value(u.type))
                if env.rules.unit_value(unit.type) > 0:
                    grant_units(env, slot, unit.type, 2 if golden(card) else 1, unit.phantom)
        if value(env, slot) >= 6000:
            targets = [i for i in live_slots(env) if i != slot and value(env, i) > 0]
            if targets:
                take_cards(env, max(targets, key=lambda i: value(env, i)), (slot,))


def forget(env, slot, event):
    if event.kind is EventKind.SELF_SELL_PRE:
        for target in adjacent(env, slot, right=False):
            receiver = env.state.board[target]
            if not receiver.dark_container and receiver.template_id not in (95, 96, 97, 98, 99, 100):
                receiver.dark_container = True
                receiver.effect_text += 'DarkContainer,'
            units = [u.type for u in event.card.units if env.rules.unit_filters.nonspecial[u.type]]
            for kind in units:
                event.card.units.remove(next(u for u in event.card.units if u.type == kind))
                award(env, (target,), ((kind, 1),))


def horn(env, slot, event):
    if event.kind is EventKind.SELL_PRE:
        candidates = [u.type for u in event.card.units if env.rules.unit_filters.nonspecial[u.type]]
        if candidates:
            award(env, (slot,), ((max(candidates, key=env.rules.unit_value), 1),))


def random_unit(env):
    excluded = {'HerculesLanderFlying', 'Tosh', 'PlanetaryFortress2', 'NarudXelNaga',
                'KerriganChar', 'KerriganGhostLab', 'HerculesLanderFlying2', 'SiegeTankSieged',
                'SiegeBreakerSieged', 'MengskSiegeTankSieged', 'Warbot', 'Mothership',
                'ArbiterMP', 'Raynor01', 'WidowMineBurrowed', 'LiberatorAG', 'OpsLiberatorAG',
                'ZerglingCarbot', 'StargateWarp', 'MarineWarfield2'}
    units = env.rules.generated['random_unit_types']
    while True:
        kind = units[env.rng.randint(1, len(units)) - 1]
        if 250 <= env.rules.unit_value(kind) <= 1500 and kind not in excluded:
            return kind


def shadow_army(env, slot, event):
    if event.kind is EventKind.ROUND_END:
        count = sum(env.state.board[i].unit_type3 for i in live_slots(env))
        count = count if golden(env.state.board[slot]) else count // 2
    elif event.kind is EventKind.GAIN_SHADOW_ANY:
        count = 2 if golden(env.state.board[slot]) else 1
    else:
        return
    for _ in range(count):
        award(env, (slot,), ((random_unit(env), 1),))


def mech_infection(env, slot, event):
    if event.kind is EventKind.ROUND_END:
        hatch(env, slot, (('NovaInfestedBanshee', 2 if golden(env.state.board[slot]) else 1),))
    elif event.kind is EventKind.SELL_PRE and aura(env, (116,)) == slot:
        card = event.card
        power = sum(env.rules.unit_value(u.type) for u in card.units if not u.phantom)
        power += env.state.positions['gv_献祭卡牌额外资源'][event.subject]
        if card.race in (1, 4) and power >= 3600:
            award(env, (slot,), (('StukovApocalisk', 1),))


def altar(env, slot, event):
    # Its combat bonus and dispatch to other players are outside this task.
    pass


def transfer_opponent(env, slot, event):
    # This effect only grants combat units to the opposing player.
    pass


def testing_card(env, slot, event):
    if event.kind is EventKind.ROUND_END and aura(env, (171,)) == slot:
        env.state.testing_units = [u.type for u in env.state.board[slot].units]
        env.state.player['gv_临时单位数量'] = len(env.state.testing_units)
        env.state.board[slot].units = []
    elif event.kind is EventKind.ROUND_START and aura(env, (171,)) == slot:
        for kind in env.state.testing_units:
            award(env, (slot,), ((kind, 1),))


def waiting_2030(env, slot, event):
    if event.kind is EventKind.ROUND_END:
        award(env, (slot,), (('NowadaysMarine', 10),))
    elif event.kind is EventKind.ROUND_START:
        from .terran import mission
        mission(env, slot, 14, 4)
    elif event.kind is EventKind.MISSION_SELF and env.state.board[slot].custom[14] == 4:
        targets = live_slots(env)
        if targets:
            target = max(targets, key=lambda i: value(env, i))
            take_cards(env, target, (slot,))


HANDWRITTEN = {76: kerrigan, 78: breakfast, 80: random_upgrades, 81: xiaoming,
               82: cloud, 83: departing_juice, 84: wind, 85: forget, 92: horn,
               114: shadow_army, 116: mech_infection, 136: altar,
               170: transfer_opponent, 171: testing_card, 94: waiting_2030}
