"""Entity-local, typed observations: the only policy observation encoding.

Identifiers are an explicit vocabulary, never hashes or tokens of display text.
The whitelist is based on native rule dependencies, not sampled variance.
"""
import hashlib
import json

import numpy as np

from .state import Card, TargetKind, UnsupportedRule


ENCODING = 'structured-v2'
CHOICE_PURPOSES = ('', 'card_variant', 'greedy', 'remove_upgrade', 'remove_upgrade_gold', 'scorched_earth')
BEHAVIORS = ('template', 'miner', 'egg', 'inert', 'queen')
BRANCHES = {86: range(4), 137: range(3), 140: range(3), 143: range(3), 146: range(5)}
# Economy inputs and persistent rule counters. UI/debug/export-only counters
# are deliberately absent. Pointer and categorical inputs are encoded below.
PLAYER_FEATURES = (
    'gv_玩家的酒馆等级', 'gv_玩家的晶体矿数', 'gv_玩家的晶体矿上限',
    'gv_玩家的瓦斯数', 'gv_玩家的瓦斯上限', 'gv_玩家的升级费用',
    'gv_玩家免费刷新次数', 'gv_玩家免费刷新次数之中仅限本回合的部分',
    'gv_玩家主动刷新陈列商品需要晶体矿数', 'gv_玩家升级需要的瓦斯数',
    'gv_玩家每回合瓦斯补充数', 'gv_玩家出售上场卡牌的晶体矿数',
    'gv_玩家出售暂存卡牌获得晶体矿', 'gv_玩家目前三连价格每次购买完之后就恢复为3',
    'gv_玩家目前卡牌价格不包括三连每次购买完之后就恢复为3',
    'gv_卡牌的升级数量的当前上限', 'gv_能量场范围', 'gv_陈列商品被锁定',
    'gv_阻止玩家刷新', 'gv_阻止补充卡牌', 'gv_阻止购买卡牌',
    'gv_本次升级酒馆等级可进行', 'gv_虫卵可孵化任何单位',
    'gv_多次抉择变量', 'gv_奖励触发器_死亡之握已经记录过首张卡牌',
    'gv_探机彩蛋', 'gv_斯托科夫结果', 'gv_沃菲尔德触发次数',
    'gv_虫后蟑螂变化总数', 'gv_当前回合已出售首张具有英雄单位的卡牌',
    'gv_本回合夺取发生次数', 'gv_贪得无厌触发次数', 'gv_核弹计数器新',
)
BOARD_POINTERS = ('gv_玩家已选择的卡牌', 'gv_玩家正在出售的卡牌',
                  'gv_要添加效果的目标卡牌索引', 'gv_狛枝凪斗效果第1次应用卡索引')
BOARD_NUMERIC = ('gv_StopAnyPylonEffect', 'gv_StopVoidPylonEffect',
                 'gv_献祭卡牌额外资源', 'gv_献祭生命值', 'gv_空降计数器')
BOARD_TEMPLATE = 'gv_泽拉图记录卡牌模板'
# These arrays use their own indices (length 21), NOT the seven board slots.
INDEXED_ARRAYS = ('gv_泽拉图找到卡牌', 'gv_泽拉图找到卡牌计数器',
                  'gv_泽拉图找到卡牌额外奖励计数器', 'gv_玩家拥有的额外技能',
                  'gv_玩家拥有的额外技能叠加数量')
CATEGORIES = {'race': tuple(range(4)), 'identity': tuple(range(11)),
              'subtype': tuple(range(5)), 'option_kind': tuple(range(5))}
SCALAR_INDICES = (4, 5, 6, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18)
SCALAR_NAMES = ('tier', 'upgrade_count', 'unit_count', 'gold', 'sale_protected',
                'evolved3', 'unit_type3', 'custom2', 'custom3', 'custom4',
                'custom5', 'custom6', 'units2')
BASE_INDICES = (0, 1, 2) + tuple(3+i for i in SCALAR_INDICES) + tuple(range(22, 44)) + (47, 48, 49, 50, 51, 52)
BASE_NAMES = ('zone', 'slot', 'occupied') + SCALAR_NAMES + tuple('custom:'+str(i) for i in range(21)) + (
    'power', 'option_boolean', 'option_accepts_mouse', 'linked_slot', 'origin_gold', 'role_index', 'gas_delta')
LOCAL_NAMES = ('pool_remaining',) + BOARD_NUMERIC + tuple('pointer:'+n for n in BOARD_POINTERS) + (
    'selected_shop', 'deployment_source', 'deployment_id_matches', 'narud_destroyed', 'artanis_guard', 'hero_source', 'hero_target')
# Hero IDs follow heroes.NAMES (1..64); only the first slot is populated (one hero per player).
HERO_SLOTS = 4
HERO_VOCAB = 96
from .heroes import FEATURES, IDS, GOLDEN_UPGRADE
from .observation_base_power import card_base_power, observation_base_power, PROTOCOL as BASE_POWER_PROTOCOL
HERO_FEATURES = ('skill_available',) + FEATURES


def signed_log(value):
    value = np.asarray(value, dtype=np.float32)
    return np.sign(value) * np.log1p(np.abs(value))


def mutable(value):
    from collections.abc import Mapping
    if isinstance(value, Mapping):
        return {k: mutable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [mutable(v) for v in value]
    return value


class EntityObservationEncoder:
    def __init__(self, rules):
        self.rules = rules
        names = ['padding'] + ['unit:' + name for name in rules.schema['units']]
        names += ['upgrade:' + str(i) for i in range(1, 41)]
        names += ['effect:' + str(i) for i in sorted(rules.templates)]
        names += ['template:' + str(i) for i in sorted(rules.templates)]
        names += ['branch:{}:{}'.format(t, v) for t, values in BRANCHES.items() for v in values]
        names += ['behavior:' + name for name in BEHAVIORS]
        names += ['choice:' + name for name in CHOICE_PURPOSES]
        names += ['operation:' + name for name in ('receive_card', 'display_card', 'display_upgrade',
                                                   'add_upgrade', 'remove_upgrade', 'branch', 'scorched_earth')]
        names += ['phase:' + name for name in ('shop', 'selection', 'target', 'choice', 'terminal')]
        names += ['target:' + item.value for item in TargetKind]
        names += ['option_mode:' + name for name in ('', 'd', 'dd', '0', '1')]
        names += ['footer:decline_upgrade', 'flag:dark_container', 'count:war_pig_warps',
                  'meta:origin', 'meta:gold', 'meta:role_index', 'meta:option_value',
                  'selection:none', 'selection:deploy', 'timing:start', 'timing:end',
                  'reward:greedy', 'reward:dehaka_discover', 'reward:remaining',
                  'reward:order', 'reward:end', 'target:queued', 'target:end']
        self.vocabulary = names
        self.templates = {i: Card.from_template(t) for i, t in rules.templates.items()}
        expected = set(BOARD_NUMERIC + (BOARD_TEMPLATE,) + INDEXED_ARRAYS)
        if expected != {name for name, _ in rules.schema['position_arrays']}:
            raise ValueError('Position array inventory changed; audit structured-v2 semantics')
        for name in PLAYER_FEATURES + BOARD_POINTERS:
            if name not in rules.observation_defaults['player']:
                raise ValueError('Unknown native observation dependency: '+name)
        extra = ['field:'+name for name in INDEXED_ARRAYS + (BOARD_TEMPLATE,)]
        extra += ['index:'+str(i) for i in range(21)]
        extra += ['memory:death_grip_race', 'memory:mobilized_units', 'memory:end', 'entry:value']
        extra += ['race:'+str(i) for i in CATEGORIES['race']]
        extra += ["choice:" + name for name in ("hero_discover", "hero_reserve3", "hero_reserve5", "hero_raynor")]
        extra += ["hero:initial_units", "hero:golden_upgrade", "hero:reserved3", "hero:reserved5"]
        self.vocabulary += extra
        self.vocabulary += ['choice:hero_cyclone', 'footer:hero_cancel']
        self.vocabulary += ['choice:hero_evolution', 'choice:hero_viking', 'footer:hero_evolution_refresh',
                            'hero:raise_tier', 'hero:lower_tier', 'hero:destroy_discover']
        from .heroes_fourth import PURPOSES
        self.vocabulary += ['choice:' + name for name in PURPOSES]
        self.vocabulary += ['behavior:infected', 'behavior:factory', 'hero:next_page',
                            'hero:menu_tier', 'hero:menu_race', 'memory:hero_purchased', 'memory:hero_temporary']
        self.vocabulary += ['choice:hero_oracle', 'memory:aldaris_discounts']
        from .heroes_sixth import PURPOSES as SIXTH_PURPOSES
        self.vocabulary += ['choice:'+p for p in SIXTH_PURPOSES]
        self.vocabulary += ['behavior:outlaw','footer:hero_medivac_decline',
                            'memory:science','memory:medivac','memory:adun','hero:adun_cost']
        if len(self.vocabulary) != len(set(self.vocabulary)):
            raise ValueError('Duplicate structured-v2 token')
        self.ids = {name: i for i, name in enumerate(self.vocabulary)}
        self.card_features = BASE_NAMES + LOCAL_NAMES + tuple(
            name+':'+str(value) for name, values in CATEGORIES.items() for value in values) + (
            'shop_purchase_price', 'shop_triple_price')
        self.global_features = ('round', 'steps', 'power_scaled') + PLAYER_FEATURES + tuple(
            'pack:'+str(i) for i in range(1, 13)) + tuple('weight:'+str(i) for i in range(7, 16)) + (
            'turn_actions', 'turn_action_limit', 'remaining_turn_actions', 'pending_choices',
            'pending_targets', 'pool_total', 'mobilized_count', 'temporary_unit_count')

    def token(self, name, value=1, kind=3):
        try:
            return [self.ids[name], value, kind]
        except KeyError:
            raise UnsupportedRule('structured observation identifier: ' + name) from None

    def schema(self):
        schema = mutable(self.rules.schema)
        schema.update(version=16, observation_encoding=ENCODING, rule_tokens=[],
                      rules_fingerprint=self.rules.fingerprint,
                      structured_tokens=self.vocabulary, vocab_size=len(self.vocabulary),
                      entity_link_relations=True)
        schema.pop('hash', None)
        schema.update(version=16, card_power_observation=BASE_POWER_PROTOCOL, army_power_observation=BASE_POWER_PROTOCOL, observation_encoding=ENCODING, policy_architecture='structured-v4',
                      card_features=list(self.card_features), global_features=list(self.global_features),
                      card_scalars=list(self.card_features[3:]),
                      card_categories={k: list(v) for k, v in CATEGORIES.items()},
                      counters=list(PLAYER_FEATURES), position_arrays=[(name, 8) for name in BOARD_NUMERIC],
                      board_template_field=BOARD_TEMPLATE, indexed_context_arrays=list(INDEXED_ARRAYS),
                      pool_encoding='shared-template-count-pooling-v1',
                      mask_empty_keys=True, same_template_relations=True,
                      candidate_aware_kind_head=True, final_layer_norm=True,
                      action_variants='footer-and-hero-activation-v2',
                      hero_slots=HERO_SLOTS, hero_vocab_size=HERO_VOCAB,
                      shop_prices='actual-ordinary-and-triple-shared-with-payment-v1',
                      hero_features=list(HERO_FEATURES), hero_ids=dict(IDS))
        from .effect_catalog import build
        schema['effect_catalog'] = build(self.rules)
        schema.pop('hash', None)
        schema['hash'] = hashlib.sha256(json.dumps(schema, sort_keys=True, ensure_ascii=False,
                                                   separators=(',', ':')).encode('utf8')).hexdigest()
        return schema

    def option_sequence(self, state, choice, option):
        from .heroes_sixth import PURPOSES as SIXTH_PURPOSES
        if choice.purpose in SIXTH_PURPOSES:
            result=[self.token('choice:'+choice.purpose,kind=6),self.token('meta:option_value',option.value,9)]
            if option.kind==3: result.append(self.token('upgrade:'+str(option.value),kind=2))
            if choice.purpose=='hero_adun' and option.kind:
                cost=state.hero_catalog[state.hero_offers[option.affected]][2]
                result.append(self.token('hero:adun_cost',cost,9))
            return result
        if choice.purpose == 'hero_oracle':
            result = [self.token('choice:hero_oracle', kind=6)]
            if option.kind == 0:
                return result + [self.token('hero:next_page', option.value, 6)]
            return result + [self.token('operation:add_upgrade', kind=6), self.token('upgrade:'+str(option.value), kind=2)]
        from .heroes_fourth import PURPOSES, STARPORT_UNITS
        if choice.purpose in PURPOSES:
            result = [self.token('choice:' + choice.purpose, kind=6)]
            if choice.purpose == 'hero_starport' and STARPORT_UNITS[option.value]:
                result.append(self.token('unit:' + STARPORT_UNITS[option.value], kind=0))
            elif choice.purpose in ('hero_overseer', 'hero_jukebox_race'):
                result.append(self.token('race:' + str(option.value), kind=6))
            elif choice.purpose == 'hero_jukebox_card':
                result.append(self.token('hero:next_page', option.value, 6) if option.kind == 0
                              else self.token('operation:receive_card', kind=6))
            else:
                result.append(self.token('meta:option_value', option.value, 9))
            return result
        if choice.purpose == 'hero_evolution':
            original, replacement = option.value_string.split('|')
            return [self.token('choice:hero_evolution', kind=6),
                    self.token('unit:' + original, value=option.value, kind=0),
                    self.token('unit:' + replacement, value=option.value, kind=0)]
        if choice.purpose == 'hero_viking':
            return [self.token('choice:hero_viking', kind=6), self.token(
                ('hero:raise_tier', 'hero:lower_tier', 'hero:destroy_discover')[option.value - 1], kind=6)]
        if choice.purpose == 'hero_cyclone':
            return [self.token('choice:hero_cyclone', kind=6), self.token('race:' + str(option.value), kind=6)]
        if choice.purpose == "hero_raynor":
            result = [self.token("choice:hero_raynor", kind=6)]
            if option.value == 1:
                return result + [self.token("hero:golden_upgrade", kind=6), self.token("upgrade:" + str(GOLDEN_UPGRADE), kind=2)]
            result.append(self.token("hero:initial_units", kind=6))
            card = state.board[choice.linked]
            if card and card.template_id in self.rules.templates:
                for unit in self.templates[card.template_id].units:
                    if self.rules.unit_filters.nonspecial[unit.type]:
                        result.append(self.token("unit:" + unit.type, kind=0))
            return result
        result = [self.token('choice:' + choice.purpose, kind=6)]
        if choice.purpose == 'card_variant':
            origin = state.board[choice.linked] or state.retired_cards.get(choice.linked)
            # Gold war brothers executes branch 3 even though its UI value is 1.
            value = 3 if choice.role_template == 86 and origin and origin.gold else option.value
            result += [self.token('operation:branch', kind=6),
                       self.token('branch:{}:{}'.format(choice.role_template, value), kind=4)]
        elif choice.purpose == 'scorched_earth':
            result += [self.token('operation:scorched_earth', kind=6),
                       self.token('meta:option_value', option.value, 9)]
        elif option.kind in (3, 4):
            operation = ('remove_upgrade' if choice.purpose in ('remove_upgrade', 'remove_upgrade_gold')
                         else 'add_upgrade' if option.kind == 4 else 'display_upgrade')
            result += [self.token('operation:' + operation, kind=6),
                       self.token('upgrade:' + str(option.value), kind=2)]
        elif option.kind in (1, 2):
            result.append(self.token('operation:' + ('receive_card' if option.kind == 1 else 'display_card'), kind=6))
        else:
            raise UnsupportedRule('untyped structured choice')
        if option.value_string:
            result.append(self.token('option_mode:' + option.value_string, kind=7))
        return result

    @staticmethod
    def linked_slot(state, choice, option=None):
        from .heroes_fourth import PURPOSES
        if choice.purpose in PURPOSES:
            return 0
        if choice.purpose == 'hero_oracle':
            instance = choice.linked
        elif option is not None and option.kind == 4:
            instance = option.affected
        elif choice.footer == 'decline_upgrade':
            instance = choice.linked
        else:
            return choice.linked
        return next((i for i, c in enumerate(state.board) if c and c.instance_id == instance), 0)

    def card_sequence(self, card):
        result = []
        for unit in card.units:
            token = self.token('unit:' + unit.type, kind=int(unit.phantom))
            if result and result[-1][0] == token[0] and result[-1][2] == token[2]:
                result[-1][1] += 1
            else:
                result.append(token)
        result += [self.token('upgrade:' + str(u), kind=2) for u in card.upgrades]
        result.append(self.token('behavior:' + card.behavior, kind=5))
        # Keep role ordering and each role's ordered branches, including fusion.
        for role in card.rules:
            result.append(self.token('effect:' + str(role.template)))
            result += [self.token('branch:{}:{}'.format(role.template, v), kind=4) for v in role.variant]
        if card.dark_container:
            result.append(self.token('flag:dark_container', kind=5))
        if card.war_pig_warps:
            result.append(self.token('count:war_pig_warps', card.war_pig_warps, 5))
        return result

    def context_sequence(self, env, choice):
        state = env.state
        phase = ('terminal' if state.done else 'selection' if state.selection else 'target' if state.target
                 else 'choice' if choice else 'shop')
        result = [self.token('phase:' + phase, kind=10)]
        if choice:
            result.append(self.token('choice:' + choice.purpose, kind=6))
            if choice.role_template:
                result.append(self.token('effect:' + str(choice.role_template)))
            result += [self.token('meta:origin', self.linked_slot(state, choice), 8),
                       self.token('meta:role_index', choice.role_index, 9)]
            if choice.footer:
                result.append(self.token('footer:' + choice.footer, kind=6))
            if choice.footer2:
                raise UnsupportedRule('structured second choice footer')
        for index, target in enumerate(([state.target] if state.target else []) + state.target_queue):
            if index or state.target is None:
                result.append(self.token('target:queued', kind=6))
            result += [self.token('target:' + target.kind.value, kind=6),
                       self.token('meta:origin', target.origin, 8), self.token('meta:gold', int(target.gold), 9),
                       self.token('target:end', kind=6)]
        if state.selection:
            result.append(self.token('selection:' + state.selection.purpose, kind=6))
            if state.selection.template:
                result.append(self.token('template:' + str(state.selection.template)))
        for timing, queue in (('start', state.round_start_rewards), ('end', state.round_end_rewards)):
            for reward in queue:
                result += [self.token('timing:' + timing, kind=11), self.token('reward:' + reward.kind, kind=6),
                           self.token('meta:origin', reward.origin, 8)]
                if reward.kind == 'greedy':
                    template, remaining, order = state.greedy_data[reward.payload]
                    result += [self.token('template:' + str(template)),
                               self.token('reward:remaining', remaining, 9), self.token('reward:order', order, 9)]
                result.append(self.token('reward:end', kind=6))
        for tier in (3, 5):
            template = env.state.hero_state.get("reserved" + str(tier), 0)
            if template:
                result += [self.token("hero:reserved" + str(tier), kind=12), self.token("template:" + str(template))]
        race = env.state.player['gv_奖励触发器_死亡之握已经记录的卡牌种族']
        result += [self.token('memory:death_grip_race', kind=12), self.token('race:'+str(race), kind=12)]
        # Selling the source removes its units from the board. Their types and
        # order still determine the pending transfer and cannot be reconstructed.
        targets = ([env.state.target] if env.state.target else []) + env.state.target_queue
        if any(target.kind is TargetKind.MOBILIZE_TRANSFER for target in targets):
            result.append(self.token('memory:mobilized_units', kind=12))
            for kind in env.state.mobilized_units:
                token = self.token('unit:'+kind, kind=12)
                if result[-1][0] == token[0]:
                    result[-1][1] += 1
                else:
                    result.append(token)
            result.append(self.token('memory:end', kind=12))
        for name in INDEXED_ARRAYS:
            for index, value in enumerate(env.state.positions[name]):
                if not value:
                    continue
                result += [self.token('field:'+name, kind=12), self.token('index:'+str(index), kind=12)]
                result.append(self.token('template:'+str(value)) if name == 'gv_泽拉图找到卡牌'
                              else self.token('entry:value', value, 12))
        if choice and choice.purpose in ('hero_jukebox_race', 'hero_jukebox_card'):
            result.append(self.token('hero:menu_tier', choice.linked, 12))
            if choice.purpose == 'hero_jukebox_card':
                result.append(self.token('hero:menu_race', choice.linked2, 12))
        if env.state.hero == '飞蛇':
            result.append(self.token('memory:hero_purchased', kind=12))
            result += [self.token('template:' + str(t), kind=12) for t in sorted(env.state.hero_purchased)]
            result.append(self.token('memory:end', kind=12))
        if env.state.hero in ('干扰者','王虫') and env.state.temporary_units:
            result.append(self.token('memory:hero_temporary', kind=12))
            for unit in env.state.temporary_units:
                token = self.token('unit:' + unit.type, kind=int(unit.phantom))
                if result[-1][0] == token[0] and result[-1][2] == token[2]:
                    result[-1][1] += 1
                else:
                    result.append(token)
            result.append(self.token('memory:end', kind=12))
        if state.hero == '阿尔达瑞斯':
            from .heroes_fifth import DISCOUNTS
            result.append(self.token('memory:aldaris_discounts', kind=12))
            result += [self.token('index:'+str(slot), state.hero_state[key], 12)
                       for slot,key in enumerate(DISCOUNTS, 1)]
            result.append(self.token('memory:end', kind=12))
        if state.hero_units:
            result.append(self.token('memory:science',kind=12))
            result += [self.token('unit:'+u,kind=0) for u in state.hero_units if u]
            result.append(self.token('memory:end',kind=12))
        if state.hero_stock:
            from collections import Counter
            result.append(self.token('memory:medivac',kind=12))
            result += [self.token('template:'+str(t),count,12) for t,count in sorted(Counter(state.hero_stock).items())]
            result.append(self.token('memory:end',kind=12))
        if state.hero_offers:
            result.append(self.token('memory:adun',kind=12))
            for index in state.hero_offers:
                kind,value,cost=state.hero_catalog[index]
                result += [self.token(('template:' if kind==1 else 'upgrade:')+str(value),kind=12),self.token('hero:adun_cost',cost,9)]
            result.append(self.token('memory:end',kind=12))
        return np.asarray(result, dtype=np.float32)

    def observe(self, env):
        # Arrays remain owned by this observation; no mutable output aliases
        # templates or caches.
        state, choice = env.state, env.state.choices[0] if env.state.choices else None
        rows = choice.rows if choice else ()
        cards = [self.templates.get(state.shop[i]) for i in range(1, 15)] + state.board[1:]
        cards += [self.templates.get(rows[i].value) if i < len(rows) and rows[i].kind in (1, 2)
                  else None for i in range(min(len(rows), 32))]
        features = np.zeros((53, len(self.card_features)), dtype=np.float32)
        base = np.zeros((53, len(BASE_INDICES)), dtype=np.float32)
        # Physical slots are fixed, including absent discovery entries. Fill
        # their coordinates in bulk instead of visiting 32 empty options.
        base[:8, 1] = range(1, 9)
        base[8:14, 0] = 1
        base[8:14, 1] = range(1, 7)
        base[14:21, 0] = 2
        base[14:21, 1] = range(1, 8)
        base[21:, 0] = 3
        base[21:, 1] = range(1, 33)
        obs = dict(ids=np.zeros((53, 2), dtype=np.int64),
                   links=np.zeros(53, dtype=np.int64),
                   present=np.zeros(53, dtype=np.bool_), sequences=[])
        local_features = np.zeros((53, len(LOCAL_NAMES)), dtype=np.float32)
        if not hasattr(self, '_v2_template_features'):
            self._v2_template_features = {}
            self._v2_categories = {}
        from .heroes import targets
        hero_targets = targets(env)
        for index, card in enumerate(cards):
            zone, slot = ((0, index+1) if index < 8 else
                          (1, index-7) if index < 14 else
                          (2, index-13) if index < 21 else (3, index-20))
            occupied = card is not None and bool(card.template_id)
            option = rows[slot-1] if zone == 3 and slot <= len(rows) else None
            obs['present'][index] = occupied or option is not None
            base[index, 2] = int(occupied)
            sequence = []
            if occupied:
                if zone in (0, 1):
                    key = (card.template_id, env.attribute_upgrades)
                    if key not in self._v2_template_features:
                        scalars = card.scalars()
                        values = [scalars[i] for i in SCALAR_INDICES] + card.custom + [card_base_power(self.rules, card)]
                        self._v2_template_features[key] = (np.asarray(values, dtype=np.float32),
                                                          np.asarray(self.card_sequence(card), dtype=np.float32))
                    values, tokens = self._v2_template_features[key]
                    base[index, 3:38] = values
                    sequence = tokens
                else:
                    scalars = card.scalars()
                    base[index, 3:16] = [scalars[i] for i in SCALAR_INDICES]
                    base[index, 16:38] = card.custom + [card_base_power(self.rules, card)]
                    sequence = self.card_sequence(card)
                obs['ids'][index, 0] = (self.rules.schema['pool_size']+4 if card.template_id==-10 else
                                       card.template_id if card.template_id>=0 else self.rules.schema['pool_size']-card.template_id)
            if option:
                linked = self.linked_slot(state, choice, option)
                origin = (state.board[linked] or state.retired_cards.get(linked)) if linked else None
                gas = 2 if choice.purpose == 'remove_upgrade_gold' else 1 if choice.purpose == 'remove_upgrade' else 0
                base[index, 38:] = option.boolean, option.accepts_mouse, linked, bool(origin and origin.gold), choice.role_index, gas
                obs['links'][index] = 14 + linked if linked and state.board[linked] else 0
                sequence += self.option_sequence(state, choice, option)
            elif zone == 2 and state.target and state.target.origin and occupied:
                obs['links'][index] = 14 + state.target.origin
            obs['sequences'].append(sequence.copy() if isinstance(sequence, np.ndarray)
                                    else np.asarray(sequence or [[0, 0, 0]], dtype=np.float32))
            local = local_features[index]
            if zone == 3 and option is None:
                # Unused discovery slots have no card/category/pointer state.
                # Preserve even the unusual zero-template membership feature.
                local[13] = 0 in state.narud_destroyed
                continue
            template = card.template_id if card else 0
            local[0] = env.pool.remaining[template] if template > 0 else 0
            if 14 <= index < 21:
                slot = index-13
                local[1:6] = [state.positions[name][slot] for name in BOARD_NUMERIC]
                local[6:10] = [state.player[name] == slot for name in BOARD_POINTERS]
                recorded = state.positions[BOARD_TEMPLATE][slot]
                if recorded:
                    obs['sequences'][index] = np.concatenate((obs['sequences'][index], np.asarray([
                        self.token('field:'+BOARD_TEMPLATE, kind=12), self.token('template:'+str(recorded))], np.float32)))
                # An empty physical slot may still hold semantic position state.
                obs['present'][index] |= bool(any(local[1:10]) or recorded)
            elif index < 14:
                slot = index+1
                local[10] = state.player['gv_玩家已选择的陈列商品'] == slot
                local[11] = bool(state.selection and state.selection.shop_slot == slot)
                local[12] = bool(state.shop_ids[slot] and state.shop_ids[slot] == state.player['gv_定点部署id核实'])
                obs['present'][index] |= bool(any(local[10:13]))
            local[13] = template in state.narud_destroyed
            local[14] = bool(card and card.artanis_guard)
            if 14 <= index < 21:
                local[15] = state.hero_state.get("source") == index - 13
                local[16] = index - 13 in hero_targets
                obs["present"][index] |= bool(local[15] or local[16])
            start = len(BASE_INDICES) + len(local)
            if card:
                key = (card.race, card.identity, card.subtype)
                if key not in self._v2_categories:
                    vector = np.zeros(20, dtype=np.float32)
                    offset = 0
                    for name, value in zip(('race', 'identity', 'subtype'), key):
                        values = CATEGORIES[name]
                        if value not in values:
                            raise UnsupportedRule('categorical '+name+': '+str(value))
                        vector[offset+values.index(value)] = 1
                        offset += len(values)
                    self._v2_categories[key] = vector
                features[index, start:start+20] = self._v2_categories[key]
            if option:
                values = CATEGORIES['option_kind']
                if option.kind not in values:
                    raise UnsupportedRule('categorical option_kind: '+str(option.kind))
                features[index, start+20+values.index(option.kind)] = 1
            if zone == 0 and occupied:
                price_start = self.card_features.index('shop_purchase_price')
                features[index, price_start:price_start+2] = signed_log([env.purchase_price(template, shop_slot=slot),
                                                   env.purchase_price(template, triple=True, shop_slot=slot)])
        # Separate arrays preserve output isolation even when a caller mutates
        # one of the padding sequences. No shared mutable padding cache.
        obs['sequences'].extend(np.zeros((1, 3), dtype=np.float32) for _ in range(53-len(cards)))
        local_features[len(cards):, 13] = 0 in state.narud_destroyed
        features[:, :len(BASE_INDICES)] = signed_log(base)
        features[:, len(BASE_INDICES):len(BASE_INDICES)+len(LOCAL_NAMES)] = signed_log(local_features)
        obs['context'] = self.context_sequence(env, choice)
        obs['mask'] = np.asarray(env.action_mask(), dtype=np.bool_)
        obs['cards'] = features
        limit, used = env.turn_action_limit, env.turn_steps
        globals_ = [state.round, state.steps, observation_base_power(env)/env.scale]
        globals_ += [state.player[name] for name in PLAYER_FEATURES]
        globals_ += [int(i in state.packs) for i in range(1, 13)] + list(env.weights)
        globals_ += [used, limit, max(0, limit-used) if limit else -1, len(state.choices),
                     len(state.target_queue)+int(state.target is not None), sum(env.pool.remaining),
                     len(state.mobilized_units), len(state.temporary_units)]
        obs['global'] = signed_log(globals_)
        obs['pool'] = np.asarray(env.pool.remaining, dtype=np.float32)
        obs['heroes'] = np.zeros(HERO_SLOTS, dtype=np.int64)
        obs['hero_features'] = np.zeros((HERO_SLOTS, len(HERO_FEATURES)), dtype=np.float32)
        if state.hero:
            from .heroes import available
            obs['heroes'][0] = IDS[state.hero]
            from .heroes_third import DRILL_POINTS_CAP
            # Apply before signed_log, including externally imported live-game state.
            obs['hero_features'][0] = signed_log([available(env)] + [
                min(DRILL_POINTS_CAP, state.hero_state[key]) if key == 'drill_points'
                else state.hero_state[key] for key in FEATURES])
        return obs
