"""Four economy heroes, audited against the map's actual event handlers.

The existing generic fields keep their coordinates: used is the once-per-game
skill flag, progress is core overload / Oracle's remaining extra refund.
Per-good Aldaris discounts are saved explicitly and exposed in context tokens.
"""
from .state import ChoiceOption

NAMES = ('母舰核心', '先知', '阿尔达瑞斯', '航母')
DISCOUNTS = tuple('aldaris_discount' + str(i) for i in range(1, 9))
ORACLE_STAGE = 14
ORACLE_PAGES = ((4, 6, 8), (5, 7, 9))


def initialize(env):
    if env.state.hero == '先知':
        env.state.player['gv_卡牌的升级数量的当前上限'] += 1
        env.state.hero_state['progress'] = 1
    elif env.state.hero == '阿尔达瑞斯':
        env.state.hero_state.update(dict.fromkeys(DISCOUNTS, 0))


def round_start(env):
    if env.state.hero == '先知':
        env.state.hero_state['progress'] = 1


def round_end(env):
    h = env.state.hero_state
    if env.state.hero == '母舰核心':
        h['progress'] = 0
    elif env.state.hero == '阿尔达瑞斯':
        locked = env.state.player['gv_陈列商品被锁定']
        for slot, key in enumerate(DISCOUNTS, 1):
            h[key] = int(locked and bool(env.state.shop[slot]))


def cleared(env, slot):
    if env.state.hero == '阿尔达瑞斯' and 1 <= slot <= 8:
        env.state.hero_state[DISCOUNTS[slot-1]] = 0


def purchased(env, slot, template):
    if env.state.hero == '母舰核心' and 1 <= slot <= 8 and not env.state.shop[slot]:
        # The map's purchase-post handler runs AFTER entry/triple/deployment.
        # An entry effect that already filled the slot prevents both operations.
        if env.state.hero_state['progress']:
            env.change_minerals(1)
        race = env.rules.templates[template].race
        tier = env.state.player['gv_玩家的酒馆等级']
        replacement = env.pool.draw(env.rng, tier, tuple(i == race for i in range(4)))
        env._set_good(slot, replacement)


def discount(env, slot):
    return (env.state.hero_state[DISCOUNTS[slot-1]]
            if env.state.hero == '阿尔达瑞斯' and slot is not None and 1 <= slot <= 8 else 0)


def targets(env):
    cap = env.state.player['gv_卡牌的升级数量的当前上限']
    return [slot for slot, card in enumerate(env.state.board) if card and len(card.upgrades) < cap]


def available(env):
    if env.state.hero_state['used']:
        return False
    if env.state.hero in ('母舰核心', '航母'):
        return True
    return env.state.hero == '先知' and bool(targets(env))


def activate(env):
    h = env.state.hero_state
    if env.state.hero == '先知':
        h['stage'] = ORACLE_STAGE
    else:
        h['used'] = 1
        if env.state.hero == '母舰核心':
            h['progress'] = 1
        elif env.state.hero == '航母':
            p = env.state.player
            p['gv_玩家的升级费用'] = max(0, p['gv_玩家的升级费用'] - 6)


def oracle_menu(env, instance, page=0):
    choice = env._new_choice('', linked=instance, footer='hero_cancel')
    choice.purpose, choice.return_unselected = 'hero_oracle', False
    choice.options = tuple(ChoiceOption(4, value, instance) for value in ORACLE_PAGES[page])
    if page == 0:
        choice.options += (ChoiceOption(0, 1, value_string='next', title='下一页'),)


def select(env, slot):
    h = env.state.hero_state
    oracle_menu(env, env.state.board[slot].instance_id)
    h['used'], h['stage'], h['source'] = 1, 0, 0


def choose(env, choice, option):
    if choice.purpose == 'hero_oracle' and option.kind == 0:
        oracle_menu(env, choice.linked, page=1)


def cancel(env, choice):
    if choice.purpose == 'hero_oracle':
        env.state.hero_state['used'] = 0


def decline_upgrade(env):
    h = env.state.hero_state
    if env.state.hero == '先知' and h['progress']:
        env.change_gas(1)  # Ordinary cancel already returns one; this is the extra one.
        h['progress'] = 0
