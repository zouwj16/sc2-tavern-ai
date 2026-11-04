"""Hero vocabulary (64 IDs, 63 enabled) and economy rules for the first sixteen heroes.

Hero activation and each subsequent selection are separate policy decisions.
No joint source/target action or interpreter fallback is used.
"""
import random

from .state import Action, ChoiceOption, InvalidAction
from .events import grant_units
from .mechanics import TARGETED
from . import heroes_second as second
from . import heroes_third as third
from . import heroes_fourth as fourth
from . import heroes_fifth as fifth
from . import heroes_sixth as sixth
from . import hero_zagara

# The order defines checkpoint hero IDs 1..64 (hero.weight rows); never reorder.
NAMES = (('工蜂', '副官', '米拉', '响尾蛇', '异龙', '诺娃', '收割者', '雷诺',
          '大力神', '阿塔尼斯', '锻炉', '护盾电池', '蟑螂', '追猎者', '矿骡', '探机')
         + second.NAMES + third.NAMES + fourth.NAMES + fifth.NAMES + ('执政官',) + sixth.NAMES + ('扎加拉',))
IDS = {name: i + 1 for i, name in enumerate(NAMES)}
# Zagara has an ID and an embedding row but is not enabled yet: 63 supported heroes.
DISABLED_NAMES = ('扎加拉',)
SUPPORTED_NAMES = tuple(name for name in NAMES if name not in DISABLED_NAMES)


def supported_names(profile=None):
    """Resolve a new task's scope without renumbering implemented heroes."""
    profile = profile or {}
    fixed = profile.get('hero')
    names = (fixed,) if fixed else profile.get('hero_pool') or SUPPORTED_NAMES
    if any(name not in IDS for name in names):
        raise ValueError('Unknown hero in task scope')
    if fixed in DISABLED_NAMES:
        raise ValueError('Hero temporarily disabled: ' + fixed)
    result = tuple(dict.fromkeys(name for name in names if name not in DISABLED_NAMES))
    if not result:
        raise ValueError('Hero scope contains no supported heroes')
    return result


GOLDEN_UPGRADE = 6  # Upgrade-definition ID; not the combat buff enum.
FEATURES = ('used', 'stage', 'source', 'progress', 'upgraded', 'first_buy',
            'mira_tier', 'forge_points', 'entry_count', 'artanis_used',
            'debt', 'free_refreshes', 'mineral_bonus', 'reserved3', 'reserved5',
            'received3', 'received5') + second.FEATURES + third.FEATURES + fourth.FEATURES + sixth.FEATURES


def hero_for_seed(seed, pool):
    """Independent identity RNG shared by reset and balanced evaluation."""
    return random.Random(int(seed) ^ 0x4845524f).choice(pool) if pool else ""


def initialize(env):
    env.state.hero_state = dict.fromkeys(FEATURES, 0)
    second.initialize(env)
    third.initialize(env)
    fourth.initialize(env)
    fifth.initialize(env)
    sixth.initialize(env)
    round_start(env)
    if env.state.hero == '大力神':
        # The source queues five-star selection before three-star selection.
        for tier in (5, 3):
            choice = discover(env, tier, purpose='hero_reserve' + str(tier), delayed=True)
            choice.return_unselected = True


def discover(env, tier, *, purpose='hero_discover', delayed=False, zerg=False):
    choice = env._new_choice('')
    choice.purpose = purpose
    choice.return_unselected = zerg or delayed
    if zerg:
        values = [env.pool.draw(env.rng, tier, (False, True, False, False)) for _ in range(4)]
    else:
        env.pool.prepare_discover(env.rng, minimum=tier, maximum=tier)
        values = [env.pool.take_discover(i) for i in range(1, 4)]
        if not delayed:
            env.pool.take_discover(4)  # Source consumes its fourth draw without offering it.
    choice.options = tuple(ChoiceOption(2 if delayed else 1, v, affected=1) for v in values if v)
    if not choice.options:
        env.state.choices.remove(choice)
    return choice


def round_start(env):
    hero_zagara.round_start(env)
    sixth.round_start(env)
    fifth.round_start(env)
    second.round_start(env)
    third.round_start(env)
    name, h, p = env.state.hero, env.state.hero_state, env.state.player
    h['first_buy'] = 0
    if name == '工蜂':
        (env.change_gas if env.state.round % 2 else env.change_minerals)(1)
    elif name == '副官':
        p['gv_玩家免费刷新次数'] = h['free_refreshes'] + 1
        p['gv_玩家免费刷新次数之中仅限本回合的部分'] = 0
        env.change_minerals(h['mineral_bonus'])
        h['mineral_bonus'] = 0
    elif name == '米拉':
        if h['mira_tier'] > 1:
            h['mira_tier'] -= 1
    elif name == '追猎者':
        h['progress'] = 0
    elif name == '矿骡':
        h['used'] = h['debt']
        if h['debt']:
            p['gv_玩家的晶体矿数'] = 2
        h['debt'] = 0
    elif name in ('探机', '大力神', '执政官'):
        h['used'] = 0
    elif name == '诺娃' and any(not env.state.shop[i] for i in range(9, 15)):
        # The map samples two distinct entries among its first seven auxiliaries.
        values = env.rng.sample(list(range(154, 161)), 2)
        choice = env._new_choice('')
        choice.purpose = 'hero_discover'
        choice.return_unselected = False
        choice.options = tuple(ChoiceOption(1, v, affected=1) for v in values)


def round_end(env):
    sixth.round_end(env)
    fifth.round_end(env)
    second.round_end(env)
    h, p = env.state.hero_state, env.state.player
    if env.state.hero == '副官':
        h['free_refreshes'] = p['gv_玩家免费刷新次数']
        h['mineral_bonus'] = int(p['gv_玩家的晶体矿数'] > 0)


def entered(env, slot):
    name, h, card = env.state.hero, env.state.hero_state, env.state.board[slot]
    if card is None:
        return
    fourth.entered(env, slot)
    sixth.entered(env, slot)
    if name == '米拉':
        if card.tier > h['mira_tier']:
            env.change_minerals(1)
        h['mira_tier'] = card.tier
    elif name == '探机':
        grant_units(env, slot, 'Pylon', 1)
    elif name == '锻炉' and card.template_id != -1:
        h['forge_points'] = min(999, h['forge_points'] + 1)
    elif name == '阿塔尼斯':
        h['entry_count'] += 1
        if h['entry_count'] >= 10 and not h['artanis_used'] and not card.artanis_guard:
            h['artanis_used'] = 1
            if any(role.template == 64 for role in card.rules):
                for unit in ('AlarakChampion', 'VorazunChampion', 'FenixChampion'):
                    grant_units(env, slot, unit, 1)
            else:
                card.artanis_guard = True
                card.gold, card.evolved3, card.sale_protected = True, False, False
                card.name, card.identity, card.tier, card.race = '阿塔尼斯', 8, 6, 2
                grant_units(env, slot, 'ArtanisVoid', 1)
                grant_units(env, slot, 'VoidPylon', 1)


def sold(env, card):
    fourth.sold(env, card)
    if env.state.hero == '狂热者' and card.upgrades:
        env.change_gas(1)
    if env.state.hero == '锻炉' and card.template_id != -1:
        h = env.state.hero_state
        h['forge_points'] = min(999, h['forge_points'] + 2)


def refreshed(env):
    third.refreshed(env)
    h = env.state.hero_state
    if env.state.hero == '响尾蛇' and not h['used']:
        h['progress'] += 1
        if h['progress'] >= 3:
            h['used'], h['progress'] = 1, 0
            discover(env, env.state.player['gv_玩家的酒馆等级'])
    elif env.state.hero == '追猎者':
        h['progress'] += 1
        if h['progress'] >= 3:
            h['upgraded'] = 1


def bought(env, store_triple=False):
    sixth.purchased(env)
    second.bought(env, store_triple)
    h = env.state.hero_state
    if env.state.hero == '追猎者' and (h['upgraded'] or not h['first_buy']):
        h['first_buy'] = 1
        # DoRefreshGoods explicitly unlocks the shop and refreshes all goods.
        # It also runs card refresh listeners and counts toward the upgrade.
        from .events import Event, EventKind
        env.state.player['gv_陈列商品被锁定'] = False
        env.events.emit(Event(EventKind.REFRESH_PRE))
        refreshed(env)
        env._deal_shop()
        env.events.emit(Event(EventKind.REFRESH_POST))


def upgraded(env):
    sixth.upgraded(env)
    third.upgraded(env)
    fourth.upgraded(env)
    h, tier = env.state.hero_state, env.state.player['gv_玩家的酒馆等级']
    if env.state.hero in ('异龙', '响尾蛇'):
        h['used'] = 0
    if env.state.hero == '大力神':
        if tier in (2, 4):
            env.state.player['gv_玩家的升级费用'] += 1
        if tier in (3, 5) and not h['received' + str(tier)]:
            template = h['reserved' + str(tier)]
            if template:
                env._receive_card(template)
                h['received' + str(tier)] = 1


def targets(env):
    if env.state.hero in sixth.NAMES:
        return sixth.targets(env)
    if env.state.hero == '执政官':
        from .hero_archon import targets as archon_targets
        return archon_targets(env)
    stage, source = env.state.hero_state['stage'], env.state.hero_state['source']
    if stage == fifth.ORACLE_STAGE:
        return fifth.targets(env)
    if stage >= 12:
        return fourth.targets(env)
    if stage >= 7:
        return third.targets(env)
    if stage in (5, 6):
        return second.targets(env)
    return [i for i in range(1, 8) if
            (stage == 4 and i != source) or
            (stage in (1, 2, 3) and env.state.board[i] and
             (stage != 1 or not env.state.board[i].gold and env.state.board[i].tier < 6) and
             (stage != 2 or len(env.state.board[i].units) < 200))]


def available(env):
    if env.state.hero in sixth.NAMES:
        return sixth.available(env)
    if env.state.hero == '执政官':
        return not env.state.hero_state['used'] and bool(targets(env))
    if env.state.hero in fifth.NAMES:
        return fifth.available(env)
    if env.state.hero in fourth.NAMES:
        return fourth.available(env)
    if env.state.hero in third.NAMES:
        return third.available(env)
    if env.state.hero in second.NAMES:
        return second.available(env)
    name, h, p = env.state.hero, env.state.hero_state, env.state.player
    if not name or h['used']:
        return False
    if name == '矿骡':
        return True
    if name == '异龙':
        return p['gv_玩家的晶体矿数'] >= 2
    if name == '探机':
        return p['gv_玩家的晶体矿数'] >= 1 and any(c and len(c.units) < 200 for c in env.state.board)
    if name == '雷诺':
        return any(c and not c.gold and c.tier < 6 for c in env.state.board)
    if name == '大力神':
        return any(env.state.board)
    return False


def activate(env):
    if not available(env):
        raise InvalidAction('Hero skill is unavailable')
    if env.state.hero in sixth.NAMES:
        sixth.activate(env)
        return
    if env.state.hero == '执政官':
        from .hero_archon import FIRST
        env.state.hero_state['stage'] = FIRST
        return
    if env.state.hero in fifth.NAMES:
        fifth.activate(env)
        return
    if env.state.hero in fourth.NAMES:
        fourth.activate(env)
        return
    if env.state.hero in third.NAMES:
        third.activate(env)
        return
    if env.state.hero in second.NAMES:
        second.activate(env)
        return
    name, h = env.state.hero, env.state.hero_state
    if name == '矿骡':
        env.change_minerals(env.state.player['gv_玩家的晶体矿上限'])
        h['used'], h['debt'] = 1, 1
    elif name == '异龙':
        env.change_minerals(-2)
        h['used'] = 1
        discover(env, env.state.player['gv_玩家的酒馆等级'], zerg=True)
    else:
        h['stage'] = {'雷诺': 1, '探机': 2, '大力神': 3}[name]


def select(env, slot):
    if slot not in targets(env):
        raise InvalidAction('Invalid hero target')
    if env.state.hero in sixth.NAMES:
        sixth.select(env, slot)
        return
    if env.state.hero == '执政官':
        from .hero_archon import select as archon_select
        archon_select(env, slot)
        return
    if env.state.hero in fifth.NAMES:
        fifth.select(env, slot)
        return
    if env.state.hero in fourth.NAMES:
        fourth.select(env, slot)
        return
    if env.state.hero in third.NAMES:
        third.select(env, slot)
        return
    if env.state.hero in second.NAMES:
        second.select(env, slot)
        return
    h = env.state.hero_state
    stage = h['stage']
    if stage == 3:
        h['source'], h['stage'] = slot, 4
        return
    if stage == 4:
        source = h['source']
        board = env.state.board
        board[source], board[slot] = board[slot], board[source]
        for i in (source, slot):
            if board[i]:
                board[i].location = i
        # Card-local positional metadata travels with the card.
        from .structured_observation_v2 import BOARD_NUMERIC, BOARD_TEMPLATE
        for key in BOARD_NUMERIC + (BOARD_TEMPLATE,):
            values = env.state.positions[key]
            values[source], values[slot] = values[slot], values[source]
    elif stage == 2:
        if grant_units(env, slot, 'VoidPylon', 2):
            env.change_minerals(-1)
    elif stage == 1:
        env.state.board[slot].gold = True
        choice = env._new_choice('', linked=slot)
        choice.purpose = 'hero_raynor'
        choice.return_unselected = False
        choice.options = (ChoiceOption(0, 1), ChoiceOption(0, 2))
    h['used'], h['stage'], h['source'] = 1, 0, 0


def choose(env, choice, option):
    sixth.choose(env, choice, option)
    fifth.choose(env, choice, option)
    third.choose(env, choice, option)
    fourth.choose(env, choice, option)
    if choice.purpose == 'hero_cyclone':
        env.state.hero_state['excluded_race'] = option.value + 1
    if choice.purpose.startswith('hero_reserve'):
        tier = int(choice.purpose[-1])
        env.state.hero_state['reserved' + str(tier)] = option.value
    elif choice.purpose == 'hero_raynor':
        if option.value == 1:
            from .upgrades import add
            add(env, choice.linked, GOLDEN_UPGRADE)
        else:
            card = env.state.board[choice.linked]
            if card.template_id not in env.rules.templates:
                return
            template = env.rules.templates[card.template_id]
            data = template.data
            for i in range(1, data['lv_units'] + 1):
                unit = data['lv_unitType']['values'][str(i)]
                if env.rules.unit_filters.nonspecial[unit]:
                    grant_units(env, choice.linked, unit, 1)


def purchase_discount(env, template, shop_slot=None):
    if env.state.hero in fifth.NAMES:
        return fifth.discount(env, shop_slot)
    if env.state.hero in fourth.NAMES:
        return fourth.purchase_discount(env, template)
    if env.state.hero == '使徒':
        return 2 * env.state.hero_state['adept_ready']
    return int(env.state.hero == '收割者' and template in TARGETED)
