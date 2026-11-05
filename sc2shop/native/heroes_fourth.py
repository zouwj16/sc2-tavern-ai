"""Fourth hero cohort, audited against map 1.3.5.16.

Viper's opponent copy is the user's single-player random-card replacement.
Overseer does not switch heroes. All other economy effects retain map rules.
"""
import random

from sc2shop.rounds import TRAINING_ROUNDS
from .state import Card, ChoiceOption, Unit
from .events import Event, EventKind, grant_units
from .mechanics import adjacent, change_units, live_slots, spawn_callback
from .production import physical_labs, remove_unit
from .unit_filters import selected

NAMES = ('斯台特曼', '感染虫', '斯旺', '星港', '凯瑞甘', '解放者', '干扰者',
         '休伯利安点唱机', '战列巡航舰', '眼虫', '飞蛇', '汉森博士')
FEATURES = ('stetmann_bonus', 'starport_mode', 'kerrigan_zerg', 'kerrigan_buys',
            'liberator_defender', 'disruptor_charges', 'disruptor_six',
            'viper_discount_used', 'hanson_zerg', 'hanson_pending', 'hanson_reward',
            'hanson_research1', 'hanson_research2', 'hanson_research3',
            'hanson_research4', 'hanson_research5')
STAGES = {'感染虫': 12, '斯旺': 13}
STARPORT_UNITS = ('Wraith', 'VikingFighter', 'Banshee', '')
RESEARCH = ('战地勘察', '样本日志', '新式血清', '科研成本', '采集神器')
PURPOSES = ('hero_starport', 'hero_overseer', 'hero_hanson', 'hero_jukebox_tier',
            'hero_jukebox_race', 'hero_jukebox_card')
# Snapshot metadata, deliberately outside policy FEATURES (no schema expansion).
JUKEBOX_STATE = frozenset(('jukebox_restore_round', 'jukebox_restored', 'jukebox_picks',
                          'jukebox_pick1', 'jukebox_pick2',
                          'jukebox_pick_round1', 'jukebox_pick_round2'))


def menu(env, purpose, options, *, linked=0, linked2=0):
    choice = env._new_choice('', linked=linked)
    choice.linked2 = linked2
    choice.purpose, choice.return_unselected = purpose, False
    choice.options = tuple(options)
    return choice


def initialize(env):
    if env.state.hero == '斯台特曼':
        env.state.player['gv_玩家每回合瓦斯补充数'] = 0
    prepare(env)
    round_start(env)


def prepare(env):
    name, h, p = env.state.hero, env.state.hero_state, env.state.player
    if name == '休伯利安点唱机':
        # Independent, seed-stable scheduling also supports old snapshots without
        # consuming their shop/card RNG or exposing the future round to policy.
        if 'jukebox_restore_round' not in h:
            h['jukebox_restore_round'] = random.Random(int(env.state.seed) ^ 0x4A554B45).randint(13, 15)
        if env.state.round >= h['jukebox_restore_round'] and not h.get('jukebox_restored'):
            h['used'] = 0
            h['jukebox_restored'] = 1
    if name == '解放者':
        h['used'] = 0
    if name == '凯瑞甘' and not h['kerrigan_zerg']:
        h['kerrigan_buys'] = 0
    elif name == '飞蛇':
        h['viper_discount_used'] = 0
    elif name == '解放者' and not h['liberator_defender']:
        env.change_refreshes(1 + int(p['gv_玩家的酒馆等级'] >= 4), True)
    elif name == '干扰者':
        h['disruptor_charges'] = 1 if h['disruptor_six'] else 2
    elif name == '眼虫':
        p['gv_阻止购买卡牌'] = env.state.round < 4
        if env.state.round == 4:
            menu(env, 'hero_overseer', (ChoiceOption(0, race, title=label)
                 for race, label in ((0, '人族'), (2, '神族'), (1, '虫族'), (3, '中立'))))
            if p['gv_玩家的酒馆等级'] < 3:
                p['gv_玩家上次的升级费用'] = p['gv_玩家的升级费用']
                p['gv_玩家的酒馆等级'], p['gv_玩家的升级费用'] = 3, 9
                env.events.emit(Event(EventKind.TAVERN_UPGRADE))


def round_start(env):
    name, h = env.state.hero, env.state.hero_state
    if name == '感染虫':
        h['used'] = 0
    elif name == '星港':
        h['used'] = 0
        starport_start(env)
    elif name == '汉森博士':
        if h['hanson_zerg']:
            env.change_gas(1)
        elif h['hanson_reward']:
            h['hanson_reward'] = 0
            env._receive_card(16)  # Map template: 斯台特曼.


def round_end(env):
    name, h, p = env.state.hero, env.state.hero_state, env.state.player
    if name == '星港':
        starport_end(env)
    elif name == '干扰者':
        for template in env.state.shop[9:15]:
            if template and env.rules.templates[template].identity != 3:
                data = env.rules.templates[template].data
                for i in range(1, data['lv_units'] + 1):
                    if len(env.state.temporary_units) < 2000:
                        env.state.temporary_units.append(Unit(data['lv_unitType']['values'][str(i)]))
        p['gv_玩家利用的临时卡牌数量'] = max(0, (len(env.state.temporary_units) - 1) // 200)


def extra_round_end(env):
    h, p = env.state.hero_state, env.state.player
    if (env.state.hero == '汉森博士' and not h['hanson_zerg']
            and h['hanson_research2'] and p['gv_陈列商品被锁定']):
        p['gv_玩家的升级费用'] = max(0, p['gv_玩家的升级费用'] - 1)


def entered(env, slot):
    name, h = env.state.hero, env.state.hero_state
    if name == '斯台特曼':
        upgrade_discover(env, slot, *env.rules.generated['random_upgrade_bounds'])
    elif name == '凯瑞甘' and h['kerrigan_zerg']:
        upgrade_discover(env, slot, *env.rules.economy['upgrade_ranges']['4'])
    elif name == '战列巡航舰':
        h['used'] = 0


def upgrade_discover(env, slot, first, last):
    candidates = list(range(first, last + 1))
    values = [candidates.pop(env.rng.randint(0, len(candidates) - 1)) for _ in range(3)]
    card = env.state.board[slot]
    env.state.player['gv_要添加效果的目标卡牌索引'] = slot
    choice = env._new_choice('', linked=card.instance_id)
    choice.return_unselected = False
    choice.options = tuple(ChoiceOption(4, value, affected=card.instance_id) for value in values)


def upgraded(env):
    name, h, p = env.state.hero, env.state.hero_state, env.state.player
    tier = p['gv_玩家的酒馆等级']
    if name == '斯台特曼':
        env.change_gas(1)
        if tier == 4:
            h['stetmann_bonus'] = 1
        if h['stetmann_bonus'] and p['gv_玩家的瓦斯数'] < p['gv_玩家的瓦斯上限']:
            env.change_gas(1)
            h['stetmann_bonus'] = 0
    elif name == '凯瑞甘' and not h['kerrigan_zerg']:
        env.change_refreshes(1, True)
    elif name == '解放者' and not h['liberator_defender'] and tier == 4:
        env.change_refreshes(1, True)
    elif name == '干扰者' and tier == 6:
        h['disruptor_six'] = 1
    elif name == '战列巡航舰':
        env.events.emit(Event(EventKind.ROUND_END))
    elif name == '汉森博士' and not h['hanson_zerg']:
        if tier in (2, 4, 6):
            h['hanson_pending'] += 1
            hanson_menu(env)


def extra_upgraded(env):
    h, p = env.state.hero_state, env.state.player
    if env.state.hero == '汉森博士' and not h['hanson_zerg'] and h['hanson_research4']:
        tier = min(6, p['gv_玩家的晶体矿数'])
        if tier > 0:
            from .heroes_third import discover_three
            env.change_minerals(-p['gv_玩家的晶体矿数'])
            discover_three(env, tier)


def sold(env, card):
    h = env.state.hero_state
    if (env.state.hero == '汉森博士' and not h['hanson_zerg']
            and h['hanson_research5'] and card.race == 2):
        for slot in adjacent(env, card.location):
            if env.rng.uniform(0, 100) <= 50:
                grant_units(env, slot, 'Marine', 2)
            else:
                grant_units(env, slot, 'Marauder', 1)


def purchased(env, template, discount_applied=True):
    h = env.state.hero_state
    if env.state.hero == '飞蛇':
        if template not in env.state.hero_purchased and discount_applied:
            h['viper_discount_used'] = 1
        env.state.hero_purchased.add(template)
    elif env.state.hero == '凯瑞甘' and not h['kerrigan_zerg']:
        h['kerrigan_buys'] += 1
        if h['kerrigan_buys'] == 5:
            h['kerrigan_zerg'] = 1
            p = env.state.player
            p['gv_玩家的瓦斯上限'] -= 6
            env.change_gas(-6)
            for slot in live_slots(env):
                card = env.state.board[slot]
                if card.template_id > 0:
                    data = env.rules.templates[card.template_id].data
                    for i in range(1, data['lv_units'] + 1):
                        grant_units(env, slot, data['lv_unitType']['values'][str(i)], 1)


def purchase_discount(env, template):
    if env.state.hero == '解放者':
        return 1 if env.state.hero_state['liberator_defender'] else -1
    if env.state.hero == '飞蛇':
        return int(not env.state.hero_state['viper_discount_used'] and template not in env.state.hero_purchased)
    return 0


def targets(env):
    if env.state.hero == '感染虫':
        return [i for i in live_slots(env) if env.state.board[i].race == 0]
    if env.state.hero == '斯旺':
        return [i for i in live_slots(env) if env.state.board[i].behavior != 'factory' and any(
            selected(env.state.board[i].units, env.rules.unit_filters.mechanical_nonspecial,
                     include_phantoms=False))]
    return []


def disruptor_reserves(env):
    # Map's non-derived helper checks a named template in 1..300, not its
    # identity enum. In particular the starting Outlaws/StarGate qualify.
    return [i for i in range(9, 15) if 0 < env.state.shop[i] <= 300 and
            1 <= env.rules.templates[env.state.shop[i]].tier <= 6 and
            env.rules.templates[env.state.shop[i]].identity != 3]


def available(env):
    name, h = env.state.hero, env.state.hero_state
    if name == '斯旺':
        return bool(targets(env))
    if name == '星港':
        # The setting is consumed only at the next round start. Commit once;
        # repeated menus (including switching back and forth) add no outcome.
        return not h['used'] and env.state.round < TRAINING_ROUNDS
    if name == '干扰者':
        return h['disruptor_charges'] > 0 and bool(disruptor_reserves(env))
    if h['used']:
        return False
    if name == '飞蛇':
        return env.state.player['gv_玩家的酒馆等级'] >= 4
    if name == '休伯利安点唱机':
        return env.state.player['gv_玩家的酒馆等级'] >= 2
    if name in ('战列巡航舰', '解放者'):
        return True
    return name == '感染虫' and bool(targets(env))


def activate(env):
    name, h, p = env.state.hero, env.state.hero_state, env.state.player
    if name in STAGES:
        h['stage'] = STAGES[name]
        return
    if name == '星港':
        menu(env, 'hero_starport', (ChoiceOption(0, i, title=label,
             accepts_mouse=i != h['starport_mode'])
             for i, label in enumerate(('怨灵', '维京战机', '女妖', '暂停转化'))))
        return
    if name == '解放者':
        h['liberator_defender'] = 1 - h['liberator_defender']
        p['gv_阻止玩家刷新'] = p['gv_阻止补充卡牌'] = bool(h['liberator_defender'])
        if not h['liberator_defender']:
            env.change_refreshes(1 + int(p['gv_玩家的酒馆等级'] >= 4), True)
    elif name == '干扰者':
        for slot in disruptor_reserves(env):
            tier = env.rules.templates[env.state.shop[slot]].tier
            env._clear_good(slot, return_to_pool=True)
            env._set_good(slot, env.pool.draw(env.rng, -tier))
        h['disruptor_charges'] -= 1
        return
    elif name == '战列巡航舰':
        if p['gv_玩家的酒馆等级'] > 1:
            p['gv_玩家的酒馆等级'], p['gv_玩家的升级费用'] = 1, 6
        p['gv_陈列商品被锁定'] = False
        env.events.emit(Event(EventKind.REFRESH_PRE))
        env._deal_shop()
        env.events.emit(Event(EventKind.REFRESH_POST))
    elif name == '飞蛇':
        tier = p['gv_玩家的酒馆等级']
        # Each step keeps half the remaining probability; tier one takes
        # the entire tail (six tavern: 50,25,12.5,6.25,3.125,3.125%).
        while tier > 1 and env.rng.random() >= .5:
            tier -= 1
        template = env.pool.draw(env.rng, -tier)
        if template:
            env._receive_card(template)
    elif name == '休伯利安点唱机':
        current_tier = p['gv_玩家的酒馆等级']
        menu(env, 'hero_jukebox_tier', (ChoiceOption(0, tier, title='★' * tier,
             accepts_mouse=tier == current_tier) for tier in range(1, current_tier + 1)))
    h['used'] = 1


def select(env, slot):
    card, h = env.state.board[slot], env.state.hero_state
    if env.state.hero == '感染虫':
        remove_unit(env, slot, 'Reactor', -1)
        card.template_id, card.name, card.identity, card.race = -3, '被感染的' + card.name, 8, 1
        card.gold, card.evolved3, card.sale_protected = True, False, False
        card.behavior, card.rules = 'infected', ()
        card.dark_container, card.war_pig_warps = False, 0
        card.effect_text = '每回合结束时，注卵这张卡牌中的随机一个单位'
        h['used'] = 1
    elif env.state.hero == '斯旺':
        index = 0
        while index < len(card.units):
            unit = card.units[index]
            if not unit.phantom and env.rules.unit_filters.mechanical_nonspecial[unit.type]:
                card.units[index] = card.units[-1]
                card.units.pop()
                factory_part(env)
            else:
                index += 1
    h['stage'], h['source'] = 0, 0


def factory_part(env):
    slot = next((i for i in live_slots(env) if env.state.board[i].behavior == 'factory'), 0)
    if not slot:
        slot = next((i for i in range(1, 8) if env.state.board[i] is None), 0)
        if not slot:
            return
        env.state.next_board_id += 1
        card = Card(-2, '机械工厂', 0, 0, 9, 0, [], [],
                    '每回合结束时，每个科技挂件获得2零件；制造70/45/30/15',
                    location=slot, instance_id=env.state.next_board_id, gold=True, behavior='factory')
        env.state.board[slot] = card
        env.state.player['gv_玩家的上一个新场上卡牌当时的位置'] = slot
        for name in ('gv_献祭卡牌额外资源', 'gv_献祭生命值'):
            env.state.positions[name][slot] = 0
        for name in ('gv_StopAnyPylonEffect', 'gv_StopVoidPylonEffect'):
            env.state.positions[name][slot] = False
        grant_units(env, slot, 'TechLab', 1)
    grant_units(env, slot, 'Part', 1)


def custom_event(env, slot, event):
    if event.kind is not EventKind.ROUND_END:
        return
    card = env.state.board[slot]
    if card.behavior == 'infected' and card.units:
        for attempt in range(100):
            unit = card.units[env.rng.randint(0, len(card.units) - 1)]
            if env.rules.unit_filters.nonspecial[unit.type]:
                if attempt < 99:
                    spawn_callback(env, ((unit.type, 1),), slot)
                break
    elif card.behavior == 'factory':
        grant_units(env, slot, 'Part', 2 * physical_labs(env))
        for price, products in ((70, (('SJHyperion', 1),)),
                (45, (('Battlecruiser2', 6), ('VikingFighter', 8))),
                (30, (('ThorAP2', 3), ('WarHound', 4))),
                (15, (('SiegeTank', 2), ('Goliath', 3)))):
            if sum(u.type == 'Part' and not u.phantom for u in card.units) >= price:
                remove_unit(env, slot, 'Part', price)
                for unit, count in products:
                    for _ in range(count):
                        grant_units(env, slot, unit, 1)


def starport_start(env):
    filters = env.rules.unit_filters
    target = STARPORT_UNITS[env.state.hero_state['starport_mode']]
    if not target:
        return
    variants = {row['lv_原类型']: row['lv_精英变种']
                for row in env.rules.static_arrays['gv_精英单位类型']['values'].values()}
    for slot in live_slots(env):
        candidates = [u.type for u in selected(env.state.board[slot].units,
                      filters.ground_nonspecial, include_phantoms=False)]
        for kind in candidates[:max(0, env.state.player['gv_玩家的酒馆等级'] - 1)]:
            replacement = ('Battlecruiser2' if filters.heroic[kind]
                           else variants.get(target, target) if kind in variants.values() else target)
            change_units(env, slot, kind, replacement, phantoms=False)


def starport_end(env):
    filters = env.rules.unit_filters
    for slot in live_slots(env):
        card = env.state.board[slot]
        candidates = [u.type for u in card.units if not u.phantom
                      and u.type not in ('WarpPrism', 'Blimp2', 'Observer') + STARPORT_UNITS
                      and filters.air_only_nonhero_nonspecial[u.type]]
        if candidates:
            highest = max(candidates, key=env.rules.unit_value)
            for original in STARPORT_UNITS[:3]:
                if any(u.type == original and not u.phantom for u in card.units):
                    change_units(env, slot, original, highest, phantoms=False)
                    break


def hanson_menu(env):
    h = env.state.hero_state
    if h['hanson_pending'] and not any(c.purpose == 'hero_hanson' for c in env.state.choices):
        options = [ChoiceOption(0, i, title=label) for i, label in enumerate(RESEARCH, 1)
                   if not h['hanson_research' + str(i)]]
        if options:
            menu(env, 'hero_hanson', options)
        else:
            h['hanson_pending'] = 0


def jukebox_cards(env, tier, race):
    # Regular templates end at 150. The map deliberately includes inactive packs.
    return [i for i, t in env.rules.templates.items() if i <= 150 and t.tier == tier
            and t.race == race and t.identity not in (2, 4) and i not in env.banned_cards]


def jukebox_page(env, tier, race, offset=0):
    cards = jukebox_cards(env, tier, race)
    end = offset + 3 if len(cards) - offset > 4 else len(cards)
    options = [ChoiceOption(2, template) for template in cards[offset:end]]
    if end < len(cards):
        options.append(ChoiceOption(0, end, value_string='next', title='下一页'))
    menu(env, 'hero_jukebox_card', options, linked=tier, linked2=race)


def choose(env, choice, option):
    h = env.state.hero_state
    if choice.purpose == 'hero_starport':
        h['starport_mode'] = option.value
        h['used'] = 1
    elif choice.purpose == 'hero_overseer':
        from .heroes_third import colossus_receive
        env.pool.prepare_discover(env.rng, repeats=True, race=option.value, minimum=3, maximum=3)
        for _ in range(2):
            template = env.pool.take_discover(1)
            if template:
                colossus_receive(env, template)
    elif choice.purpose == 'hero_jukebox_tier':
        menu(env, 'hero_jukebox_race', (ChoiceOption(0, race, title=label,
             accepts_mouse=bool(jukebox_cards(env, option.value, race)))
             for race, label in ((0, '人族'), (1, '虫族'), (2, '神族'), (3, '中立'))), linked=option.value)
    elif choice.purpose == 'hero_jukebox_race':
        jukebox_page(env, choice.linked, option.value)
    elif choice.purpose == 'hero_jukebox_card':
        if option.value_string == 'next':
            jukebox_page(env, choice.linked, choice.linked2, option.value)
        else:
            count = h.get('jukebox_picks', 0) + 1
            h['jukebox_picks'] = count
            h['jukebox_pick' + str(count)] = option.value
            h['jukebox_pick_round' + str(count)] = env.state.round
            env._receive_card(option.value)
    elif choice.purpose == 'hero_hanson':
        h['hanson_research' + str(option.value)] = 1
        h['hanson_pending'] -= 1
        if option.value == 1:
            h['hanson_reward'] = 1
        elif option.value == 3:
            from .upgrades import add
            slots = [i for i in live_slots(env)
                     if len(env.state.board[i].upgrades) < env.state.player['gv_卡牌的升级数量的当前上限']]
            zerg = bool(slots) and all(env.state.board[i].race == 1 for i in slots)
            for slot in slots:
                add(env, slot, 10)
            if zerg:
                h['hanson_zerg'] = 1
                for i in range(1, 6):
                    h['hanson_research' + str(i)] = 0
                h['hanson_pending'], h['hanson_reward'] = 0, 0
        # Further earned researches are queued after this menu closes.


def after_choice(env):
    if env.state.hero == '汉森博士' and not env.state.hero_state['hanson_zerg']:
        hanson_menu(env)


def upgrade_options(env, slot):
    if env.state.hero == '汉森博士' and env.state.hero_state['hanson_zerg']:
        return tuple(ChoiceOption(4, value, affected=env.state.board[slot].instance_id, boolean=True)
                     for value in (20, 21, 23, 22, 24))
    return None
