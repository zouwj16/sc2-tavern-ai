"""Second cohort, audited against the 1.3.5.16 hero triggers.

State stays in the ordinary snapshot; no source interpreter runs here.
"""
from .state import ChoiceOption
from .mechanics import change_units
from .events import grant_units

NAMES = ('蒙斯克', '狂热者', '飓风', '攻城坦克', '使徒', '陆战队员', '机械哨兵', '虫后')
FEATURES = ('mengsk_cost', 'sentry_remaining', 'adept_charge', 'adept_ready', 'excluded_race')
# excluded_race is race + 1, with zero meaning no exclusion.
MENGSK_CONVERSIONS = (
    ('Battlecruiser2', 'MengskBC2'), ('ThorAP2', 'MengskThor2'),
    ('SiegeTank', 'MengskSiegeTank'), ('VikingFighter', 'MengskVikingFighter'),
    ('VikingAssault', 'MengskVikingAssault'), ('GhostLaserLines', 'GhostRG'),
    ('Marauder', 'HammerSecurity'), ('SiegeBreaker', 'MengskSiegeTank'),
    ('HelsAngelFighter', 'MengskVikingFighter'), ('HelsAngelAssault', 'MengskVikingAssault'),
    ('DominionKillTeam', 'HammerSecurity'), ('MengskMarauder', 'HammerSecurity'))


def initialize(env):
    if env.state.hero == '蒙斯克':
        env.state.hero_state['mengsk_cost'] = 8
    elif env.state.hero == '机械哨兵':
        env.state.hero_state['sentry_remaining'] = 3


def round_start(env):
    if env.state.hero in ('陆战队员', '机械哨兵', '虫后'):
        env.state.hero_state['used'] = 0
    elif env.state.hero == '使徒':
        env.state.hero_state['adept_charge'] = 0
        env.state.hero_state['adept_ready'] = 0


def round_end(env):
    if env.state.hero == '蒙斯克':
        from .heroes import discover
        h = env.state.hero_state
        if h['mengsk_cost'] == 0:
            discover(env, env.state.player['gv_玩家的酒馆等级'], zerg=True)
            h['mengsk_cost'] = 8
        h['mengsk_cost'] = max(0, h['mengsk_cost'] - 3)


def mengsk_conversion(card):
    if card:
        for original, replacement in MENGSK_CONVERSIONS:
            # The eligibility counter is exact and excludes phantoms; the
            # subsequent conversion helper preserves phantoms and morphs.
            if any(unit.type == original and not unit.phantom for unit in card.units):
                return original, replacement
    return None


def targets(env):
    if env.state.hero == '机械哨兵':
        return [i for i, c in enumerate(env.state.board) if c and c.template_id > 0 and c.tier < 5]
    if env.state.hero == '虫后':
        return [i for i, c in enumerate(env.state.board) if c]
    return []


def queen_candidates(env):
    tier = env.state.player['gv_玩家的酒馆等级']
    return any(any(env.rules.unit_filters.nonspecial[u] for u in
                   env.rules.templates[t].data['lv_unitType']['values'].values())
               for bucket in env.pool.buckets[4 * (tier - 1):4 * tier] for t in set(bucket))


def available(env):
    name, h = env.state.hero, env.state.hero_state
    minerals = env.state.player['gv_玩家的晶体矿数']
    if name == '蒙斯克':
        return minerals >= h['mengsk_cost'] and any(mengsk_conversion(c) for c in env.state.board)
    if name == '飓风':
        return not h['used']
    if h['used']:
        return False
    if name == '陆战队员':
        return minerals >= 2
    if name == '机械哨兵':
        return (minerals >= 3 and h['sentry_remaining'] > 0 and bool(targets(env))
                and any(not env.state.shop[i] for i in range(9, 15)))
    if name == '虫后':
        return minerals >= 2 and bool(targets(env)) and queen_candidates(env)
    return False


def activate(env):
    name, h = env.state.hero, env.state.hero_state
    if name == '蒙斯克':
        for slot, card in enumerate(env.state.board):
            conversion = mengsk_conversion(card)
            if conversion:
                change_units(env, slot, *conversion)
        env.change_minerals(-h['mengsk_cost'])
        h['mengsk_cost'] = 8
    elif name == '陆战队员':
        tier = env.state.player['gv_玩家的酒馆等级']
        env.change_minerals(-2)
        h['used'] = 1
        env.pool.prepare_discover(env.rng, minimum=max(1, tier - 1), maximum=max(1, tier - 1))
        choice = env._new_choice('')
        choice.purpose, choice.return_unselected = 'hero_discover', False
        values = [env.pool.take_discover(i) for i in range(1, 4 if tier >= 4 else 3)]
        choice.options = tuple(ChoiceOption(1, v, affected=1) for v in values if v)
        if not choice.options:
            env.state.choices.remove(choice)
    elif name == '飓风':
        # One committed configuration between actual shop deals. The existing
        # observed/snapshotted used flag avoids hidden action-history state.
        h['used'] = 1
        choice = env._new_choice('')
        choice.purpose, choice.return_unselected = 'hero_cyclone', False
        choice.options = tuple(ChoiceOption(0, race) for race in range(4)
                               if h['excluded_race'] != race + 1)
    else:
        h['stage'] = {'机械哨兵': 5, '虫后': 6}[name]


def select(env, slot):
    h = env.state.hero_state
    if env.state.hero == '机械哨兵':
        # Copies the template only, not gold, added units, or upgrades.
        env.change_minerals(-3)
        h['sentry_remaining'] -= 1
        env._receive_card(env.state.board[slot].template_id)
    elif env.state.hero == '虫后':
        tier = env.state.player['gv_玩家的酒馆等级']
        while True:
            template = env.pool.draw(env.rng, -tier)
            env.pool.return_card(template)
            data = env.rules.templates[template].data
            units = [data['lv_unitType']['values'][str(i)] for i in range(1, data['lv_units'] + 1)]
            units = [u for u in units if env.rules.unit_filters.nonspecial[u]]
            if units:
                break
        for unit in units:
            grant_units(env, slot, unit, 1)
        env.change_minerals(-2)
    h['used'], h['stage'], h['source'] = 1, 0, 0


def bought(env, store_triple=False):
    if env.state.hero == '使徒' and not store_triple:
        h = env.state.hero_state
        h['adept_ready'] = 0
        h['adept_charge'] += 1
        if h['adept_charge'] == 2:
            h['adept_ready'] = 1


def tripled(env):
    if env.state.hero == '使徒':
        env.state.hero_state['adept_ready'] = 1


def shop_races(env):
    excluded = env.state.hero_state.get('excluded_race', 0) if env.state.hero == '飓风' else 0
    return tuple(excluded != race + 1 for race in range(4))
