"""Third cohort: handwritten economy rules audited against map 1.3.5.16."""
from .state import ChoiceOption
from .events import grant_units
from .mechanics import remove_card, golden, change_units, same_units

NAMES = ('进化腔', '德拉肯钻机', 'SCV', '不朽者', '医疗兵', '阿巴瑟', '巨像', '维京战机')
FEATURES = ('evolution_free', 'evolution_refreshes', 'drill_points', 'scv_charges',
            'scv_uses', 'abathur_cost', 'colossus_cost')
STAGES = {'SCV': 7, '不朽者': 8, '医疗兵': 9, '阿巴瑟': 10, '维京战机': 11}
DRILL_POINTS_CAP = 12  # Deliberate training override: excess drill points are clipped, not refunded.
NORMAL = (('Corruptor', 7), ('Queen', 7), ('Hydralisk', 10), ('Zergling', 10),
          ('Roach', 10), ('Mutalisk', 10), ('Baneling', 10), ('Ravager', 7), ('PrimalFlyer', 7))
MEDIUM = (('Ultralisk2', 5), ('LurkerMP', 5), ('MutaliskViper', 10), ('HunterKiller', 10),
          ('CorruptorElite', 7), ('GuardianElite', 7), ('InfestedTerranCampaignElite', 7),
          ('Ravager2', 7), ('BroodLord', 3))
BIG = (('HotSLeviathan', 1), ('Omegalisk', 1), ('Viper', 2), ('Infestor', 2), ('Brutalisk2', 3))
KEEP_MEDIC = frozenset(('Reactor', 'TechLab', 'TechReactor', 'Pylon', 'VoidPylon'))


def initialize(env):
    h = env.state.hero_state
    if env.state.hero == '阿巴瑟':
        h['abathur_cost'] = 2
    elif env.state.hero == '巨像':
        h['colossus_cost'] = 15


def round_start(env):
    name, h = env.state.hero, env.state.hero_state
    if name in ('进化腔', '不朽者', '医疗兵', '阿巴瑟', '巨像', '维京战机'):
        h['used'] = 0
    if name == '进化腔':
        h['evolution_refreshes'] = 0
        h['evolution_free'] = 1 if env.state.round <= 1 else min(2, h['evolution_free'] + 1)
        h['used'] = int(env.state.round <= 1)
    elif name == 'SCV':
        h['scv_uses'] = 0
        if env.state.round > 1:
            h['scv_charges'] = min(5, h['scv_charges'] + 1)


def round_start_income(env):
    # PreparePhase appends this to the LIFO start-reward queue, after rewards
    # retained from the previous round. It therefore resolves before them.
    if env.state.hero == '德拉肯钻机':
        env.change_minerals(env.state.hero_state['drill_points'] // 3)


def refreshed(env):
    if env.state.hero == '巨像':
        h = env.state.hero_state
        h['colossus_cost'] = max(0, h['colossus_cost'] - 1)


def upgraded(env):
    h = env.state.hero_state
    if env.state.hero == '德拉肯钻机':
        h['used'] = 0
    elif env.state.hero == '阿巴瑟':
        h['abathur_cost'] = max(0, h['abathur_cost'] - 1)


def targets(env):
    name, h = env.state.hero, env.state.hero_state
    money = env.state.player['gv_玩家的晶体矿数']
    cards = [(i, c) for i, c in enumerate(env.state.board) if c]
    if name == 'SCV':
        return [i for i, c in cards if c.race == 0 and any(
            u.type in ('TechLab', 'Reactor') and not u.phantom for u in c.units)]
    if name == '不朽者':
        return [i for i, c in cards if c.template_id > 0 and c.tier <= 3]
    if name == '医疗兵':
        return [i for i, c in cards if any(j != i and other.template_id != -1 for j, other in cards)]
    if name == '阿巴瑟':
        return [i for i, c in cards if 1 <= c.tier <= 6 and (c.tier == 6 or money >= h['abathur_cost'])]
    if name == '维京战机':
        return [i for i, c in cards]
    return []


def available(env):
    name, h = env.state.hero, env.state.hero_state
    money = env.state.player['gv_玩家的晶体矿数']
    if name == 'SCV':
        return h['scv_charges'] > 0 and h['scv_uses'] < 2 and bool(targets(env))
    if h['used']:
        return False
    if name == '进化腔':
        return env.state.round > 1
    if name == '德拉肯钻机':
        return money > 0
    if name == '巨像':
        return money >= h['colossus_cost']
    return bool(targets(env))


def discover_three(env, tier):
    env.pool.prepare_discover(env.rng, minimum=tier, maximum=tier)
    choice = env._new_choice('')
    choice.purpose, choice.return_unselected = 'hero_discover', False
    values = [env.pool.take_discover(i) for i in range(1, 4)]
    choice.options = tuple(ChoiceOption(1, v, affected=1) for v in values if v)
    if not choice.options:
        env.state.choices.remove(choice)


def activate(env):
    name, h = env.state.hero, env.state.hero_state
    if name in STAGES:
        h['stage'] = STAGES[name]
        return
    if name == '进化腔':
        evolution_menu(env)
    elif name == '德拉肯钻机':
        amount = min(5, env.state.player['gv_玩家的晶体矿数'])
        h['drill_points'] = min(DRILL_POINTS_CAP, h['drill_points'] + amount)
        env.change_minerals(-amount)
    elif name == '巨像':
        for slot in range(1, 9):
            template = env.state.shop[slot]
            if template:
                colossus_receive(env, template)
                env._clear_good(slot, return_to_pool=any(not t for t in env.state.shop[9:15]))
        env.change_minerals(-h['colossus_cost'])
        h['colossus_cost'] = 13
    h['used'] = 1


def colossus_receive(env, template):
    from .mechanics import TARGETED
    state = env.state
    # gf_开始定点部署 returns immediately while another position selector is
    # open. Collecting several shop cards must retain the FIRST selector.
    if (state.selection and all(state.shop[9:15]) and not all(state.board[1:])
            and not env._triple_possible(template)
            and (template in TARGETED or env.rules.templates[template].identity == 3)):
        state.player['gv_玩家已选择的卡牌'] = 0
        state.player['gv_定点部署id核实'] = 0
        return
    env._receive_card(template)


def select(env, slot):
    name, h, card = env.state.hero, env.state.hero_state, env.state.board[slot]
    if name == 'SCV':
        from .production import change_addon
        change_addon(env, slot)
        h['scv_charges'] -= 1
        h['scv_uses'] += 1
    elif name == '不朽者':
        reserve = next((i for i in range(9, 15) if not env.state.shop[i]), None)
        if reserve is not None:
            env._set_good(reserve, card.template_id)
        if golden(card):
            for _ in range(2):
                env.pool.return_card(card.template_id)
        remove_card(env, slot, return_to_pool=False)
    elif name == '医疗兵':
        medic(env, slot)
    elif name == '阿巴瑟':
        tier = min(6, card.tier + 1)
        if card.tier == 6:
            p = env.state.player
            p['gv_玩家的升级费用'] = max(0, p['gv_玩家的升级费用'] - 2)
        else:
            env.change_minerals(-h['abathur_cost'])
            h['abathur_cost'] = 2
        remove_card(env, slot)
        discover_three(env, tier)
    elif name == '维京战机':
        # Commit through the normal three-way choice instead of reopening a
        # cost-free target/cancel loop. Usage is still charged on resolution.
        choice = env._new_choice('', linked=slot)
        choice.purpose, choice.return_unselected = 'hero_viking', False
        choice.options = tuple(ChoiceOption(0, i, accepts_mouse=i != 3 or card.tier > 0,
                                title=label) for i, label in enumerate(('升星', '降星', '摧毁并发现'), 1))
    if name not in ('SCV', '维京战机'):
        h['used'] = 1
    h['stage'], h['source'] = 0, 0


def medic(env, slot):
    from .production import remove_unit
    cursor = env.rng.randint(0, 6)
    removed = []
    for unit in tuple(env.state.board[slot].units):
        kind = unit.type
        if kind in KEEP_MEDIC:
            continue
        removed.append(kind)
        if env.rules.unit_filters.biological_nonspecial[kind]:
            while True:
                cursor = cursor % 7 + 1
                card = env.state.board[cursor]
                if cursor != slot and card and card.template_id != -1:
                    break
            grant_units(env, cursor, kind, 1)
    for kind in removed:
        remove_unit(env, slot, kind, 1)


def weighted(env, rows):
    value = env.rng.randint(1, sum(weight for _, weight in rows))
    for unit, weight in rows:
        value -= weight
        if value <= 0:
            return unit


def evolution_menu(env, replace=None):
    choice = env._new_choice('', footer='hero_evolution_refresh')
    choice.purpose, choice.return_unselected = 'hero_evolution', False
    options = []
    for _ in range(5):
        # Once the shrinking interval lies wholly inside the jackpot band,
        # every outcome is a jackpot (including reversed source intervals).
        roll = env.rng.randint(1, max(1, 100 - 5 * env.state.hero_state['evolution_refreshes']))
        if roll <= 20:
            count = 1 if roll <= 5 else env.rng.randint(2, 3)
            original = weighted(env, NORMAL)
            replacement = weighted(env, BIG if roll <= 5 else MEDIUM)
        else:
            original = weighted(env, NORMAL)
            count = env.rng.randint(3, 5)
            replacement = weighted(env, NORMAL)
            while replacement == original:
                replacement = weighted(env, NORMAL)
        options.append(ChoiceOption(0, count, value_string=original + '|' + replacement,
                                    title='突变', text=f'{original} → {replacement} × {count}'))
    choice.options = tuple(options)
    if replace is not None:
        env._close_choice(replace)
        env.state.choices.remove(choice)
        env.state.choices.insert(0, choice)


def can_refresh(env):
    return bool(env.state.hero_state['evolution_free'] or env.state.player['gv_玩家的晶体矿数'] >= 1)


def refresh_evolution(env, choice):
    h = env.state.hero_state
    if h['evolution_free']:
        h['evolution_free'] -= 1
    else:
        env.change_minerals(-1)
    h['evolution_refreshes'] += 1
    evolution_menu(env, replace=choice)


def evolution_target(kind, original, replacement, variants):
    elite = kind == variants.get(original) and replacement != variants.get(original)
    if same_units(kind, original) or elite or kind == 'Larva':
        return variants.get(replacement, replacement) if elite else replacement
    return None


def evolution_choices(env, choice, actions):
    kinds = {unit.type for card in env.state.board if card for unit in card.units}
    variants = {r['lv_原类型']: r['lv_精英变种']
                for r in env.rules.static_arrays['gv_精英单位类型']['values'].values()}
    valid = []
    for action in actions:
        original, replacement = choice.rows[action.index - 1].value_string.split('|')
        if any(evolution_target(kind, original, replacement, variants) for kind in kinds):
            valid.append(action)
    # An empty mutation remains a free way to close the menu, even without a reroll.
    return valid or actions[:1]


def choose(env, choice, option):
    if choice.purpose == 'hero_viking':
        card = env.state.board[choice.linked]
        if option.value == 1:
            card.tier = min(7, card.tier + 1)
        elif option.value == 2:
            card.tier = max(1, card.tier - 1)
        else:
            discover_three(env, max(1, card.tier - 1))
            remove_card(env, choice.linked)
        env.state.hero_state['used'] = 1
    elif choice.purpose == 'hero_evolution':
        original, replacement = option.value_string.split('|')
        variants = {r['lv_原类型']: r['lv_精英变种']
                    for r in env.rules.static_arrays['gv_精英单位类型']['values'].values()}
        for slot, card in enumerate(env.state.board):
            if not card:
                continue
            count = 0
            for unit in tuple(card.units):
                if count >= option.value:
                    break
                target = evolution_target(unit.type, original, replacement, variants)
                if target is not None:
                    count += change_units(env, slot, unit.type, target)
            if count:
                # No current card template subscribes to WhenAnyMutate.
                env.state.player['gv_特殊消息被占用'] = True
