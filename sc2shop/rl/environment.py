"""Numeric, no-commander training adapter over the original rule interpreter."""
from sc2shop.rounds import TRAINING_ROUNDS, spread_last_two
import hashlib
import json
import random
import re

import numpy as np

from ..env import ShopEnv, ACTION_RULES
from ..galaxy import Array
from ..transaction import transaction


# Explicit, reviewable policy: unit grants and economic upgrades do not receive
# an additional multiplier. Combat abilities count as attribute upgrades.
EXCLUDED_UPGRADES = {15: '折跃援军', 25: '黄金矿工',
                     26: '修理无人机', 38: '原始尖塔'}
ATTRIBUTE_UPGRADES = tuple(i for i in range(1, 41) if i not in EXCLUDED_UPGRADES)
CARD_SCALARS = ('lv_location2', 'lv_location', 'lv_index', 'lv_race', 'lv_star',
                'lv_effects', 'lv_units', 'lv_Identify', 'lv_Identify2',
                'lv_evolved', 'lv_evolved2', 'lv_evolved3', 'lv_unitType3',
                'lv_customValue2', 'lv_customValue3', 'lv_customValue4',
                'lv_customValue5', 'lv_customValue6', 'lv_units2')
PLAYER_GLOBALS = ('gv_玩家的酒馆等级', 'gv_玩家的晶体矿数', 'gv_玩家的晶体矿上限',
                  'gv_玩家的瓦斯数', 'gv_玩家的升级费用', 'gv_玩家免费刷新次数',
                  'gv_陈列商品被锁定', 'gv_选择场上位置中', 'gv_应用效果中',
                  'gv_玩家已选择的卡牌', 'gv_玩家已选择的陈列商品', 'gv_被交换的位置')
LEX = re.compile(r'[A-Za-z_][A-Za-z_0-9]*|[-+]?\d+(?:\.\d+)?|[^\s]')


def signed_log(x):
    x = np.asarray(x, dtype=np.float32)
    return np.sign(x) * np.log1p(np.abs(x))


class TrainingEnv(ShopEnv):
    def __init__(self, root=None, weights=None, scale=10000., shaping=True,
                 packs=None, attribute_upgrades=None, max_steps=2000, bootstrap_cache=True):
        super().__init__(root=root, max_rounds=TRAINING_ROUNDS, max_steps=max_steps, heroes=(), cache_catalog=True)
        self.cache_bootstrap=bool(bootstrap_cache)
        self.weights = np.asarray(weights if weights is not None else [1.] * 9, dtype=np.float64)
        if self.weights.shape != (9,) or not np.isfinite(self.weights).all() or (self.weights < 0).any() or self.weights.sum() <= 0:
            raise ValueError('weights must be nine nonnegative finite weights with positive sum')
        self.weights /= self.weights.sum()
        self.late_score_weights = spread_last_two(self.weights)
        if not np.isfinite(scale) or scale <= 0: raise ValueError('scale must be positive')
        self.scale, self.shaping, self.fixed_packs = float(scale), bool(shaping), packs
        self.attribute_upgrades = frozenset(ATTRIBUTE_UPGRADES if attribute_upgrades is None else attribute_upgrades)
        if not self.attribute_upgrades <= set(range(1, 41)): raise ValueError('Unknown attribute upgrade')
        self.round_scores, self.trace, self.schema = {}, [], None
        self._unit_costs = {}
        self._rule_sequences = {}

    def reset(self, seed=0, options=None):
        if options: raise ValueError('Configure training through TrainingEnv arguments')
        self.seed = int(seed)
        rng = random.Random(self.seed ^ 0x5041434b)
        self.episode_packs = list(self.fixed_packs or [1, 2, 3, rng.choice([4, 5, 6])] + sorted(rng.sample(range(7, 13), 2)))
        self.round_scores, self.trace = {}, []
        return super().reset(seed=self.seed, options={'packs': self.episode_packs, 'heroes': ()})

    def _init_schema(self):
        r = self.runtime
        # Public numeric player counters, including task/reward state. Exclude
        # engine handles and UI counters; no RNG state or future shop is exposed.
        counters, position_arrays = [], []
        for key, value in r.vm.globals.items():
            name = r.names_reverse.get(key, key)
            if not name.startswith('gv_') or any(s in name for s in ('对话框', '按钮', '图片', '文本', '控件', 'UI', '镜头', '声音')):
                continue
            if isinstance(value, Array) and value.size in (9, 13, 16, 17) and value.element_type in ('int', 'fixed', 'bool'):
                counters.append(name)
            typ = r.vm.global_types.get(key)
            if isinstance(value, Array) and value.size in (9, 13) and typ and len(typ.dims) == 2 and typ.name in ('int', 'fixed', 'bool'):
                row = value[1]
                if row.size in (8, 21): position_arrays.append((name, row.size))
        self.counter_names = sorted(set(counters) - set(PLAYER_GLOBALS))
        self.position_arrays = sorted(position_arrays)
        self.unit_names = sorted(r.host.catalog.units)
        self.unit_ids = {name: i + 1 for i, name in enumerate(self.unit_names)}
        literals = re.findall(r'"(?:\\.|[^"\\])*"', r.program.source)
        self.rule_tokens = sorted(set(t for s in literals for t in LEX.findall(s)
                                      if not re.fullmatch(r'[-+]?\d+(?:\.\d+)?', t)) | set(r.program.functions))
        self.byte_offset = len(self.unit_names) + 41
        self.number_token = self.byte_offset + 256
        self.rule_ids = {s: self.number_token+1+i for i, s in enumerate(self.rule_tokens)}
        self.pool_size = r.get('gv_卡牌模板卡池剩余数量').size
        self.schema = {'version': 6, 'action_rules': ACTION_RULES, 'units': self.unit_names, 'counters': self.counter_names,
                       'position_arrays': self.position_arrays, 'catalog': r.host.catalog.fingerprint,
                       'rule_tokens': self.rule_tokens, 'vocab_size': self.number_token+1+len(self.rule_tokens),
                       'pool_size': self.pool_size, 'card_scalars': list(CARD_SCALARS),
                       'actions': [a.__dict__ for a in self.actions], 'map': r.source_hash}
        self.schema['hash'] = hashlib.sha256(json.dumps(self.schema, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

    def rule_sequence(self, text):
        text = text or ''
        if text in self._rule_sequences: return list(self._rule_sequences[text])
        result = []
        for token in LEX.findall(text):
            if token in self.rule_ids: result.append([self.rule_ids[token], 1, 3])
            elif re.fullmatch(r'[-+]?\d+(?:\.\d+)?', token): result.append([self.number_token, float(token), 4])
            else:
                result.extend([self.byte_offset+b, 1, 5] for b in token.encode('utf8'))
        if len(self._rule_sequences) > 10000: self._rule_sequences.clear()
        self._rule_sequences[text] = tuple(result)
        return list(result)

    def unit_value(self, name):
        if name not in self._unit_costs:
            self._unit_costs[name] = int(self.runtime.call('gf_GetUnitTypeValue', 1, name))
        return self._unit_costs[name]

    def card_power(self, card, slot=0):
        value = sum(self.unit_value(card['lv_unitType'][i]) for i in range(1, card['lv_units'] + 1)
                    if not card['lv_unitType2'][i])
        if slot:
            value += int(self._p('gv_献祭卡牌额外资源')[slot])
        effects = [card['lv_effect'][i] for i in range(1, card['lv_effects'] + 1)]
        upgrades = sum(u != 6 and u in self.attribute_upgrades for u in effects)
        gold = sum(bool(c['lv_index'] and c['lv_evolved'] and c['lv_Identify'] != 8)
                   for c in [self._p('gv_cards_of_players')[i] for i in range(1, 8)])
        golden = .1 * (1 + gold) * effects.count(6) if 6 in self.attribute_upgrades else 0.
        return value * (1 + .1 * upgrades + golden)

    def power(self):
        return sum(self.card_power(c, i) for i in range(1, 8)
                   for c in [self._p('gv_cards_of_players')[i]] if c['lv_index'])

    def potential(self):
        if self.truncated: return 0.
        remaining = sum(w for t, w in enumerate(self.late_score_weights, 7) if t not in self.round_scores)
        return float(remaining * self.power() / self.scale)

    def _after_round_end(self):
        turn = self.runtime.get('gv_回合数')
        self.round_scores[turn] = self.power()

    def objective(self):
        return float(sum(w * self.round_scores.get(t, 0.) for t, w in enumerate(self.late_score_weights, 7)))

    def step(self, action):
        return super().step(int(action))

    def _step(self, action):
        old_scores = dict(self.round_scores)
        old_steps, old_truncated = self.steps, self.truncated
        before = self.potential() if self.shaping else 0.
        try:
            with transaction(self.runtime.host):
                obs, _, _, done, info = super()._step(action)
                if done and TRAINING_ROUNDS not in self.round_scores:
                    raise RuntimeError('Training episode exceeded max_steps before round 16; reproduce from seed/actions')
                reward = sum(self.late_score_weights[t-7] * value / self.scale for t, value in self.round_scores.items()
                             if 7 <= t <= TRAINING_ROUNDS and t not in old_scores)
                if self.shaping: reward += self.potential() - before
        except Exception:
            self.round_scores = old_scores
            self.steps, self.truncated = old_steps, old_truncated
            raise
        self.trace.append(self.actions.index(action))
        # Sixteen rounds is the COMPLETE finite-horizon optimization task, so
        # this is a terminal state, not a time-limit bootstrap from round 17.
        info.update(round_scores=dict(self.round_scores), objective=self.objective(), packs=self.episode_packs)
        return obs, float(reward), done, False, info

    def get_state(self):
        state = super().get_state()
        state['training'] = dict(scores=dict(self.round_scores), trace=self.trace.copy())
        return state

    def set_state(self, state):
        super().set_state(state)
        self.round_scores = dict(state['training']['scores'])
        self.trace = state['training']['trace'].copy()

    def _observe(self):
        if self.schema is None: self._init_schema()
        r = self.runtime
        templates = r.get('gv_所有卡牌模板')
        shop = self._p('gv_card_templates_of_players_in_shop')
        cards = [(templates[shop[i]] if shop[i] else None, 0 if i <= 8 else 1, i if i <= 8 else i-8)
                 for i in range(1, 15)]
        cards += [(self._p('gv_cards_of_players')[i], 2, i) for i in range(1, 8)]
        # 32 choice tokens share card encoder, with a distinct zone. Scalar
        # option metadata remains available even for non-card choices.
        choice = self._choice()
        option_meta = np.zeros((32, 5), dtype=np.float32)
        option_sequences = [[] for _ in range(32)]
        for i in range(1, 33):
            card = None
            if choice and i <= self._field(choice[1], 'lv_选项数量'):
                row = self._field(choice[1], 'lv_所有选项')[i]
                kind, value = self._field(row, 'lv_类型'), self._field(row, 'lv_值')
                option_meta[i-1] = [kind, value, self._field(row, 'lv_受影响值'),
                                    self._field(row, 'lv_布尔'), self._field(row, 'lv_接受鼠标')]
                option_sequences[i-1] = self.rule_sequence(self._field(row, 'lv_值字符串'))
                if kind in (3, 4): option_sequences[i-1].append([len(self.unit_names)+value, 1, 2])
                if kind not in (1, 2, 3, 4):
                    option_sequences[i-1] += self.rule_sequence(str(self._field(row, 'lv_标题') or '')+' '+str(self._field(row, 'lv_文本') or ''))
                if kind in (1, 2): card = templates[value]
            cards.append((card, 3, i))
        features, ids, sequences, present = [], [], [], []
        for card, zone, slot in cards:
            occupied = card is not None and bool(card['lv_index'])
            present.append(occupied or zone == 3 and bool(option_meta[slot-1].any()))
            values = [zone, slot, int(occupied)]
            seq = []
            if occupied:
                values += [card[k] for k in CARD_SCALARS]
                values += [card['lv_customValue1'][i] for i in range(21)]
                values += [self.card_power(card, slot if zone == 2 else 0)]
                for i in range(1, card['lv_units'] + 1):
                    name = card['lv_unitType'][i]
                    token = self.unit_ids[name]  # unknown types fail, never silently alias
                    phantom = int(card['lv_unitType2'][i])
                    if seq and seq[-1][0] == token and seq[-1][2] == phantom:
                        seq[-1][1] += 1
                    else: seq.append([token, 1, phantom])
                for i in range(1, card['lv_effects'] + 1):
                    seq.append([len(self.unit_names) + card['lv_effect'][i], 1, 2])
                seq += self.rule_sequence(card['lv_specialString'])
                template = card['lv_index']
                # The map uses -1/-3/-4 for transformed/generated cards.
                template = template if template >= 0 else self.pool_size - template
                if template >= self.pool_size + 5: raise ValueError('Unknown generated-card template sentinel')
                ids.append([template, 0])
            else:
                values += [0.] * (len(CARD_SCALARS) + 22)
                ids.append([0, 0])
            values += list(option_meta[slot-1]) if zone == 3 else [0.] * 5
            if zone == 3: seq += option_sequences[slot-1]
            features.append(values)
            sequences.append(np.asarray(seq or [[0, 0, 0]], dtype=np.float32))
        pool = r.get('gv_卡牌模板卡池剩余数量')
        globals_ = [r.get('gv_回合数'), self.steps, self.power() / self.scale]
        globals_ += [self._p(k) for k in PLAYER_GLOBALS + tuple(self.counter_names)]
        globals_ += [int(i in self.episode_packs) for i in range(1, 13)] + list(self.weights)
        globals_ += [pool[i] for i in range(self.pool_size)]
        for name, size in self.position_arrays:
            row = self._p(name)
            globals_ += [row[i] for i in range(size)]
        # Context distinguishes otherwise identical options/target selectors.
        globals_ += [self._field(choice[1], k) if choice else 0 for k in ('lv_关联值', 'lv_关联值2')]
        context = []
        if choice:
            for key in ('lv_执行选择触发器', 'lv_下方触发器', 'lv_下方触发器2'):
                trigger = self._field(choice[1], key)
                context += self.rule_sequence(trigger.name if trigger else '')
        trigger = self._p('gv_应用效果触发器')
        context += self.rule_sequence(trigger.name if trigger else '')
        for timing in ('开始', '结束'):
            indices = self._p('gv_玩家的回合'+timing+'奖励字符串通用池子索引')
            count = self._p('gv_玩家已经存在的回合'+timing+'奖励字符串数量')
            for i in range(1, count+1):
                context += self.rule_sequence(timing+':'+str(r.get('gv_字符串通用池子')[indices[i]] or '')+';')
        return {'cards': signed_log(features), 'ids': np.asarray(ids, dtype=np.int64),
                'sequences': sequences, 'present': np.asarray(present, dtype=np.bool_),
                'context': np.asarray(context or [[0, 0, 0]], dtype=np.float32),
                'global': signed_log(globals_), 'mask': np.asarray(self.action_mask(), dtype=np.bool_)}

    def replay_state(self):
        return {'seed': self.seed, 'actions': self.trace.copy(), 'schema': self.schema['hash']}

    def restore_replay(self, state):
        obs, _ = self.reset(state['seed'])
        if state['schema'] != self.schema['hash']: raise ValueError('Replay schema mismatch')
        for action in state['actions']: obs, _, _, _, _ = self.step(action)
        return obs
