"""Validate the native semantic state before accepting a restored snapshot."""
from sc2shop.rounds import TRAINING_ROUNDS
import math

from .state import CardRules, ChoiceOption, PendingReward, PositionSelection, TargetKind, TargetRequest, Unit, actions


# These describe the fixed state schema, not a particular game or rule set.
# In particular, never rebuild the action catalog for every historical action.
_ACTION_COUNT = len(actions())
_REWARD_INDICES = frozenset(range(1, 2001))


def validate_state(state, rules):
    def require(condition, message):
        if not condition:
            raise ValueError('Invalid snapshot ' + message)

    def finite(value):
        return isinstance(value, (int, float)) and math.isfinite(value)

    def units(values, limit):
        require(isinstance(values, list) and len(values) <= limit, 'unit collection')
        require(all(isinstance(u, Unit) and u.type in rules.units and isinstance(u.phantom, bool)
                    for u in values), 'unit metadata')

    def options(values):
        require(isinstance(values, tuple) and len(values) <= 32, 'choice row memory')
        require(all(isinstance(row, ChoiceOption) and row.kind in range(5)
                    and isinstance(row.accepts_mouse, bool) and isinstance(row.boolean, bool)
                    for row in values), 'choice rows')

    variants = {86: ((1,), (2,), (3,)), 140: ((1,), (2,)), 143: ((1,), (2,))}
    from .heroes import FEATURES, NAMES
    require(state.hero in ('',) + NAMES, 'hero identity')
    from .heroes_fourth import JUKEBOX_STATE
    from .heroes_fifth import DISCOUNTS
    extras = set(state.hero_state) - set(FEATURES)
    require(set(FEATURES) <= set(state.hero_state) and
            extras <= (JUKEBOX_STATE if state.hero == '休伯利安点唱机' else set(DISCOUNTS)
                       if state.hero == '阿尔达瑞斯' else set()), 'hero state fields')
    require(all(type(v) is int and v >= 0 for v in state.hero_state.values()), 'hero state values')
    require(0 <= state.hero_state['stage'] <= 20 and 0 <= state.hero_state['source'] <= 7, 'hero selection')
    require(isinstance(state.hero_purchased, set) and state.hero_purchased <= set(rules.templates), 'hero purchase history')
    require(state.hero_state['forge_points'] <= 999, 'forge points')
    h = state.hero_state
    if state.hero == '休伯利安点唱机' and extras:
        require(h.get('jukebox_restore_round') in (13, 14, 15), 'jukebox restore round')
        require(h.get('jukebox_restored', 0) in (0, 1) and h.get('jukebox_picks', 0) <= 2,
                'jukebox counters')
        for i in (1, 2):
            if i <= h.get('jukebox_picks', 0):
                require(h.get('jukebox_pick'+str(i)) in rules.templates and
                        1 <= h.get('jukebox_pick_round'+str(i), 0) <= TRAINING_ROUNDS, 'jukebox pick history')
    require(h['stage'] in {'雷诺': (0, 1), '探机': (0, 2), '大力神': (0, 3, 4),
                         '机械哨兵': (0, 5), '虫后': (0, 6), 'SCV': (0, 7), '不朽者': (0, 8),
                         '医疗兵': (0, 9), '阿巴瑟': (0, 10), '维京战机': (0, 11),
                         '感染虫': (0, 12), '斯旺': (0, 13), '先知': (0, 14),
                         '执政官': (0, 15, 16), '雷神': (0,17), '破坏者': (0,18),
                         '阿拉纳克': (0,19), '易爆感染体': (0,20)}.get(state.hero, (0,)), 'hero stage identity')
    require(len(state.hero_units)<=200 and all(u=='' or u in rules.units for u in state.hero_units),'science records')
    require(len(state.hero_stock)<=500 and all(t in rules.templates for t in state.hero_stock),'medivac inventory')
    require(not state.hero_catalog or len(state.hero_catalog)==50,'adun catalog capacity')
    require(all(k in (1,3) and (v in rules.templates if k==1 else str(v) in rules.upgrades) and cost>0
                for k,v,cost in state.hero_catalog),'adun catalog')
    require(not state.hero_offers or len(state.hero_offers)==5 and all(0<=i<50 for i in state.hero_offers),'adun offers')
    if state.hero == '执政官':
        from .hero_archon import partners
        require(h['source'] == 0 if h['stage'] != 16 else
                h['source'] > 0 and bool(partners(state, h['source'])), 'archon source')
        require(not h['stage'] or not h['used'], 'archon used selection')
    if state.hero == '阿尔达瑞斯':
        require(all(h.get(key) in (0, 1) for key in DISCOUNTS), 'aldaris discounts')
    if state.hero in ('母舰核心', '先知'):
        require(h['used'] in (0, 1) and h['progress'] in (0, 1), 'fifth cohort skill flags')
    require(h['starport_mode'] <= 3 and h['kerrigan_buys'] <= 5 and h['disruptor_charges'] <= 2,
            'fourth cohort counters')
    for key in ('stetmann_bonus', 'kerrigan_zerg', 'liberator_defender', 'disruptor_six',
                'viper_discount_used', 'hanson_zerg', 'hanson_reward') + tuple('hanson_research' + str(i) for i in range(1, 6)):
        require(h[key] in (0, 1), 'fourth cohort flag ' + key)
    from .heroes_third import DRILL_POINTS_CAP
    require(h['evolution_free'] <= 3 and h['drill_points'] <= DRILL_POINTS_CAP and h['scv_charges'] <= 5
            and h['scv_uses'] <= 2 and h['abathur_cost'] <= 2 and h['colossus_cost'] <= 15,
            'third cohort counters')
    require(h['mengsk_cost'] <= 8 and h['sentry_remaining'] <= 3 and h['excluded_race'] <= 4
            and h['adept_ready'] in (0, 1), 'second cohort counters')
    require(h['stage'] != 4 or h['source'] > 0 and state.board[h['source']] is not None, 'hero source card')
    for key in ('used', 'upgraded', 'first_buy', 'artanis_used', 'debt', 'mineral_bonus', 'received3', 'received5'):
        require(h[key] in (0, 1), 'hero flag ' + key)
    for tier in (3, 5):
        template = h['reserved' + str(tier)]
        require(template == 0 or template in rules.templates and rules.templates[template].tier == tier, 'hero delayed reward')
    require(state.board[0] is None, 'board sentinel')
    require(all(finite(value) for value in state.player.values()), 'player counter values')
    require(all(finite(value) for values in state.positions.values() for value in values), 'position values')
    require(all(template >= 0 for template in state.shop), 'shop sentinel')
    require(all(isinstance(value, int) and value >= 0 for value in state.shop_ids), 'shop IDs')
    require(all(isinstance(action, int) and 0 <= action < _ACTION_COUNT for action in state.trace), 'action trace')
    require(len(state.trace) == state.steps, 'trace length')
    require(all(1 <= turn <= TRAINING_ROUNDS and finite(score) for turn, score in state.round_scores.items()), 'scores')
    require(all(1 <= slot <= 7 and card.template_id == 0
                for slot, card in state.retired_cards.items()), 'retired cards')
    for card in state.board + list(state.retired_cards.values()):
        if card is None:
            continue
        units(card.units, 200)
        require(card.template_id in rules.templates or card.template_id in (-10, -3, -2, -1, 0), 'card template')
        require(card.behavior in ('template', 'miner', 'egg', 'inert', 'queen', 'infected', 'factory','outlaw'), 'card behavior')
        require(isinstance(card.rules, tuple), 'card rules')
        for role in card.rules:
            require(isinstance(role, CardRules) and role.template in rules.templates
                    and isinstance(role.variant, tuple), 'card rule identity')
            if role.variant:
                require(role.template == 146 and len(role.variant) <= 4
                        and len(set(role.variant)) == len(role.variant) and set(role.variant) <= {1,2,3,4}
                        or role.template in variants and role.variant in variants[role.template], 'card variant')
        require(all(str(upgrade) in rules.upgrades for upgrade in card.upgrades), 'card upgrades')
        require(len(card.upgrades) <= state.player['gv_卡牌的升级数量的当前上限'], 'upgrade capacity')
        require(all(finite(value) for value in card.custom + card.scalars()), 'card scalar values')
        require(isinstance(card.name, str) and isinstance(card.effect_text, str), 'display metadata')
    require(set(state.operations) == set(state.previous_operations) == {'refresh','enter','sell','triple'}, 'operation fields')
    require(all(isinstance(value, int) and value >= 0 for record in (state.operations,state.previous_operations)
                for value in record.values()), 'operation counts')
    units(state.temporary_units, 2000)
    require(all(kind in rules.units for kind in state.testing_units + state.mobilized_units), 'remembered units')
    require(state.highest_hatched is None or state.highest_hatched in rules.units, 'hatch record')
    require(state.narud_destroyed <= set(rules.templates), 'destroyed templates')
    require(isinstance(state.conditional_discover_count, int)
            and 0 <= state.conditional_discover_count <= 4, 'conditional discover count')
    require(len(state.conditional_discover_templates) == 5
            and all(i == 0 or i in rules.templates for i in state.conditional_discover_templates),
            'conditional discover templates')
    require(len(state.upgrade_counts) == 101 and all(isinstance(value,int) and value >= 0
                                                   for value in state.upgrade_counts), 'upgrade counts')
    for choice in state.choices:
        options(choice.options)
        options(choice.row_memory)
        from .heroes_sixth import PURPOSES as SIXTH_PURPOSES
        require(choice.purpose in SIXTH_PURPOSES+('','card_variant','greedy','remove_upgrade','remove_upgrade_gold',
                                  'scorched_earth', 'hero_discover', 'hero_reserve3', 'hero_reserve5', 'hero_raynor', 'hero_cyclone',
                                  'hero_viking', 'hero_evolution', 'hero_starport', 'hero_overseer', 'hero_hanson',
                                  'hero_jukebox_tier', 'hero_jukebox_race', 'hero_jukebox_card', 'hero_oracle'), 'choice purpose')
        if choice.purpose == 'hero_evolution':
            from .heroes_third import NORMAL, MEDIUM, BIG
            sources = {u for u, _ in NORMAL}
            destinations = sources | {u for u, _ in MEDIUM + BIG}
            require(len(choice.options) == 5 and choice.footer == 'hero_evolution_refresh', 'evolution menu')
            for row in choice.options:
                pair = row.value_string.split('|')
                require(row.kind == 0 and 1 <= row.value <= 5 and len(pair) == 2
                        and pair[0] in sources and pair[1] in destinations and pair[0] != pair[1], 'evolution option')
        elif choice.purpose == 'hero_viking':
            require(state.board[choice.linked] is not None and all(o.kind == 0 and o.value in (1, 2, 3)
                    for o in choice.options), 'viking options')
        # Upgrade menus reference a monotonically increasing CARD INSTANCE
        # ID, not a board slot. Buying/selling eight cards can exceed slot 7.
        # Other menus retain the original slot-based validation.
        if choice.purpose == 'hero_oracle' or choice.footer == 'decline_upgrade' or choice.options and all(o.kind == 4 for o in choice.options):
            require(isinstance(choice.linked, int) and 1 <= choice.linked <= state.next_board_id,
                    'upgrade choice instance')
        else:
            require(0 <= choice.linked <= 7, 'choice origin slot')
        require(0 <= choice.selected <= len(choice.rows), 'choice selection')
        if choice.purpose == 'card_variant':
            card = state.board[choice.linked] or state.retired_cards.get(choice.linked)
            require(card is not None and 0 <= choice.role_index < len(card.rules)
                    and choice.role_template in (86,137,140,143,146), 'choice card role')
    for index, rows in state.choice_memory.items():
        require(1 <= index <= 30, 'choice memory ID')
        options(rows)
    if state.selection is not None:
        require(isinstance(state.selection, PositionSelection) and len(state.selection.buttons) == 8
                and all(value in (0,1,2) for value in state.selection.buttons), 'position selector')
        require(state.selection.purpose in ('none','deploy') and
                (state.selection.template == 0 or state.selection.template in rules.templates), 'deployment selector')
    require(len(state.target_queue) <= 50, 'target queue capacity')
    for target in ([state.target] if state.target is not None else []) + state.target_queue:
        require(isinstance(target, TargetRequest) and isinstance(target.kind, TargetKind)
                and 0 <= target.origin <= 7, 'target request')
    allocated = []
    for timing, queue, kinds in (('开始',state.round_start_rewards,('greedy','dehaka_discover')),
                                ('结束',state.round_end_rewards,('greedy',))):
        require(len(queue) <= 40, 'round reward capacity')
        require(len(queue) == state.player['gv_玩家已经存在的回合'+timing+'奖励字符串数量'], 'round reward counter')
        for reward in queue:
            require(isinstance(reward, PendingReward) and reward.kind in kinds and 0 <= reward.origin <= 7, 'round reward')
            require(reward.kind != 'greedy' or reward.payload in state.greedy_data, 'greedy reward payload')
            allocated.append(reward.index)
    for index, (template, remaining, serial) in state.greedy_data.items():
        require(template in rules.templates and remaining in (0,1,2) and
                1 <= serial <= state.greedy_serial, 'greedy data')
        allocated.append(index)
    indices = allocated + state.reward_indices
    require(len(indices) == 2000 and set(indices) == _REWARD_INDICES, 'reward allocation stack')
