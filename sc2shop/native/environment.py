"""Handwritten white-hero economy, staged separately from formal training.

All initialized economy rules use direct Python. Unknown rules fail atomically.
Explicit policy restrictions narrow the action mask without changing effects.
"""
from sc2shop.rounds import TRAINING_ROUNDS, spread_last_two
import copy
import math
import random
from dataclasses import replace
from contextlib import contextmanager

from .structured_observation_v2 import EntityObservationEncoder
from .events import Event, EventDispatcher, EventKind
from . import heroes, scoring
from .pool import CardPool
from .snapshot_copy import clone_state
from .rules import default_packs, load_rules, APPLIED_FIXES
from .map_ai13 import VERSION as MAP_VERSION, PROGRAM_SHA256 as MAP_PROGRAM_SHA256, MAP_SHA256
from .state import (Action, Card, CardChoice, ChoiceOption, GameState, InvalidAction,
                    PositionSelection, Snapshot, TargetKind, TargetRequest, UnsupportedRule, actions)


# Orbital strike uses the ordinary +10% combat proxy. Unit-grant/economic
# upgrades retain their actual outcomes rather than an extra flat multiplier.
ATTRIBUTE_UPGRADES = frozenset(i for i in range(1, 41) if i not in (15, 25, 26, 38))


class NativeEconomy:
    supports_step_requests = True
    # Formal training/checkpoint migration remains an explicit separate action.
    migration_complete = False
    # The economy alone has no per-turn action budget; training sets both.
    turn_action_limit = turn_steps = 0
    # Live rules may weight reward power per template race (terran, zerg,
    # protoss, neutral) and per template ID; a template factor takes precedence.
    card_reward_factors = None

    def __init__(self, *, packs=None, weights=None, scale=10000., shaping=True,
                 attribute_upgrades=None, max_steps=2000, hero="", hero_pool=None, hero_combat_horizon=30.,
                 banned_cards=None, race_power_coefficients=None, interventions=None):
        if hero and hero not in heroes.NAMES:
            raise ValueError("Unknown cohort hero: " + str(hero))
        self.hero, self.hero_pool = hero, tuple(hero_pool or ())
        if not math.isfinite(hero_combat_horizon) or hero_combat_horizon <= 0:
            raise ValueError("Positive hero combat proxy horizon required")
        self.hero_combat_horizon = float(hero_combat_horizon)
        if hero and self.hero_pool or len(set(self.hero_pool)) != len(self.hero_pool) or any(h not in heroes.NAMES for h in self.hero_pool):
            raise ValueError("Choose a fixed hero or a valid hero pool")
        if self.hero_pool:
            self.hero_pool = heroes.supported_names({'hero_pool': self.hero_pool})
        self.rules = load_rules()
        self.public_unit_values = self.rules.reward_unit_values
        from .race_power import RACES, normalize, weighted_values
        coefficients = normalize(race_power_coefficients)
        self.race_power_coefficients = tuple(coefficients[race] for race in RACES)
        self.power_unit_values = weighted_values(self.race_power_coefficients)
        from .card_bans import validate_banned_cards, REMOVED_CARDS
        self.banned_cards = tuple(sorted(set(validate_banned_cards(banned_cards, self.rules)) | REMOVED_CARDS))
        from .interventions import normalize, fingerprint, pool_overrides
        self.interventions = normalize(interventions, self.rules)
        self.interventions_hash = fingerprint(self.interventions)
        self.pool_copies = pool_overrides(self.interventions, self.banned_cards)
        self.fixed_packs = tuple(packs) if packs is not None else None
        weights = tuple(float(w) for w in (weights if weights is not None else (1.,) * 9))
        if len(weights) != 9 or any(not math.isfinite(w) or w < 0 for w in weights) or sum(weights) <= 0:
            raise ValueError('Nine finite nonnegative weights with positive sum required')
        # Keep NumPy float64 normalization identical to the observation protocol.
        import numpy as np
        normalized = np.asarray(weights, dtype=np.float64)
        normalized /= normalized.sum()
        self.weights = tuple(normalized)
        self.late_score_weights = spread_last_two(self.weights)
        if not math.isfinite(scale) or scale <= 0 or max_steps < 1:
            raise ValueError('Positive scale and step horizon required')
        self.scale, self.shaping, self.max_steps = float(scale), bool(shaping), max_steps
        self.attribute_upgrades = ATTRIBUTE_UPGRADES if attribute_upgrades is None else frozenset(attribute_upgrades)
        if not self.attribute_upgrades <= set(range(1, 41)):
            raise ValueError('Unknown attribute upgrade')
        self.actions = actions()
        self._action_ids = {action:index for index,action in enumerate(self.actions)}
        self.encoder = EntityObservationEncoder(self.rules)
        self.state = self.pool = self.rng = None
        self.events = EventDispatcher(self)

    def reset(self, seed=0, options=None):
        self.invalidate_step_scores()
        if options:
            raise ValueError('Configure the environment through constructor arguments')
        seed = int(seed)
        packs = self.fixed_packs or default_packs(seed)
        pool = CardPool(self.rules, packs, self.banned_cards, self.pool_copies)
        state = GameState(seed, tuple(packs), dict(self.rules.observation_defaults['player']),
                          {key: list(value) for key, value in self.rules.observation_defaults['positions'].items()})
        self.state, self.pool, self.rng = state, pool, random.Random(seed)
        state.hero = self.hero or heroes.hero_for_seed(seed, self.hero_pool)
        self._deal_shop()
        heroes.initialize(self)
        return self.observe(), self.info()

    # Bind the shared scoring entry directly; training needs no wrapper either.
    card_power = scoring.card_power

    def _record_round_score(self):
        self.state.round_scores[self.state.round] = self.power()

    def power(self, *, unit_values=None):
        # Explicit value tables bypass the reward cache.
        cache = getattr(self, '_read_power_cache', None) if unit_values is None else None
        if cache is not None and 'power' in cache:
            return cache['power']
        # Live reward guidance weights whole cards by template race (generated
        # cards such as the egg have no template and use their own race);
        # explicit tables (public power, decompositions) stay unweighted.
        factors = self.card_reward_factors if unit_values is None else None
        def factor(card):
            races, cards = factors
            if card.template_id in cards:
                return cards[card.template_id]
            template = self.rules.templates.get(card.template_id)
            return races[template.race if template else card.race]
        from .heroes_sixth import combat_scope
        with combat_scope(self), scoring.scoring_scope(self, unit_values=unit_values):
            value = sum(self.card_power(card, self.state.positions['gv_献祭卡牌额外资源'][slot])
                        * (factor(card) if factors else 1.)
                        for slot, card in enumerate(self.state.board) if card is not None)
            if self.state.hero in ('干扰者','王虫') and self.state.temporary_units:
                value += self.card_power(Card(0, '临时援军', 0, 3, 5, 0,
                                              self.state.temporary_units, [], ''))
        if cache is not None:
            cache['power'] = value
        return value

    def change_gas(self, amount):
        p = self.state.player
        p['gv_玩家的瓦斯数'] = max(0, min(p['gv_玩家的瓦斯上限'], p['gv_玩家的瓦斯数'] + amount))

    def change_minerals(self, amount):
        p = self.state.player
        p['gv_玩家的晶体矿数'] = max(0, p['gv_玩家的晶体矿数'] + amount)

    def change_refreshes(self, amount, temporary=True):
        p = self.state.player
        total, limited = p['gv_玩家免费刷新次数'], p['gv_玩家免费刷新次数之中仅限本回合的部分']
        if amount > 0:
            total += amount
            if temporary:
                limited += amount
        elif amount < 0:
            cost = -amount
            limited = max(0, limited - (cost if temporary else max(cost - (total - limited), 0)))
            total = max(0, total - cost)
        p['gv_玩家免费刷新次数'], p['gv_玩家免费刷新次数之中仅限本回合的部分'] = total, limited

    def potential(self):
        if self.state.done:
            return 0.
        remaining = sum(w for turn, w in enumerate(self.late_score_weights, 7) if turn not in self.state.round_scores)
        return float(remaining * self.power() / self.scale)

    def objective(self):
        return float(sum(w * self.state.round_scores.get(turn, 0.) for turn, w in enumerate(self.late_score_weights, 7)))

    def _deal_shop(self):
        from .heroes_second import shop_races
        state, player = self.state, self.state.player
        if player['gv_阻止补充卡牌']:
            return
        if not player['gv_陈列商品被锁定']:
            for slot in range(1, 9):
                self._clear_good(slot, return_to_pool=True)
            if player['gv_玩家已选择的陈列商品'] <= 8:
                player['gv_玩家已选择的陈列商品'] = 0
        count = {1: 3, 2: 4, 3: 4, 4: 5, 5: 5, 6: 6}[player['gv_玩家的酒馆等级']]
        for slot in range(1, count + 1):
            if not state.shop[slot]:
                self._set_good(slot, self.pool.draw(self.rng, player['gv_玩家的酒馆等级'], shop_races(self)))
                if state.hero == '飓风' and state.shop[slot]:
                    state.hero_state['used'] = 0

    def _set_good(self, slot, template):
        if template in self.banned_cards:
            raise ValueError('Cannot offer a banned card')
        if self.state.hero == '阿尔达瑞斯' and 1 <= slot <= 8:
            from .heroes_fifth import DISCOUNTS
            self.state.hero_state[DISCOUNTS[slot-1]] = 0
        self.state.next_shop_id += 1
        self.state.shop[slot] = template
        self.state.shop_ids[slot] = self.state.next_shop_id

    def _clear_good(self, slot, *, return_to_pool):
        if return_to_pool:
            self.pool.return_card(self.state.shop[slot])
        self.state.shop[slot] = self.state.shop_ids[slot] = 0
        if self.state.hero == '阿尔达瑞斯':
            from .heroes_fifth import cleared
            cleared(self, slot)

    def _triple_possible(self, template_id):
        return sum(c.template_id == template_id and not c.gold and c.identity not in (6, 8)
                   for c in self.state.board if c) >= (1 if self.state.hero=='爆虫' else 2)

    def legal_actions(self):
        state, p = self.state, self.state.player
        if state.done:
            return []
        if state.hero_state.get("stage"):
            return [Action("position", i) for i in heroes.targets(self)]
        if state.selection:
            slots = [i for i in range(1, 8) if state.selection.buttons[i] > 0]
            if state.selection.purpose == 'deploy' and state.selection.template == 76:
                from .champions import kerrigan_deployment_slots
                slots = kerrigan_deployment_slots(self, slots)
            return [Action('position', i) for i in slots]
        if state.target:
            result = [Action('position', i) for i in state.target_slots
                      if state.board[i] and i != state.target.origin]
            return result if state.target.kind is TargetKind.HATCHERY_SALE else result + [Action('choice_button')]
        if state.choices:
            choice = state.choices[0]
            result = [Action('choose', i) for i, option in enumerate(choice.rows, 1) if option.accepts_mouse]
            from .heroes_third import can_refresh, evolution_choices
            if choice.purpose == 'hero_evolution':
                result = evolution_choices(self, choice, result)
            if choice.purpose == 'hero_starport':
                # Also constrain pending menus restored from older snapshots,
                # whose accepts_mouse flags allowed the already active mode.
                result = [a for a in result if
                          choice.rows[a.index - 1].value != state.hero_state['starport_mode']]
            if choice.footer and (choice.footer != 'hero_evolution_refresh' or can_refresh(self)):
                result.append(Action('choice_button'))
            if choice.footer2:
                result.append(Action('choice_button', 2))
            return result
        result = [Action('end_turn'), Action('freeze')]
        if heroes.available(self):
            result.append(Action('hero_skill'))
        if not p['gv_阻止玩家刷新'] and (p['gv_玩家免费刷新次数'] > 0 or p['gv_玩家的晶体矿数'] >= p['gv_玩家主动刷新陈列商品需要晶体矿数']):
            result.append(Action('refresh'))
        if p['gv_本次升级酒馆等级可进行'] and p['gv_玩家的酒馆等级'] < 6 and p['gv_玩家的晶体矿数'] >= p['gv_玩家的升级费用']:
            result.append(Action('upgrade_tavern'))
        board = [slot for slot, card in enumerate(state.board) if card]
        reserve_count = sum(bool(card) for card in state.shop[9:15])
        for slot in range(1, 9):
            if not state.shop[slot]:
                continue
            template = self.rules.templates[state.shop[slot]]
            triple = self._triple_possible(template.id)
            price = self.purchase_price(template.id, triple=triple, shop_slot=slot)
            if template.identity != 10 and (len(board) < 7 or template.identity == 3 and board or triple) and (triple or not p['gv_阻止购买卡牌']) and p['gv_玩家的晶体矿数'] >= price:
                result.append(Action('buy', slot))
            price = self.purchase_price(template.id, shop_slot=slot)
            if reserve_count < 6 and not p['gv_阻止购买卡牌'] and p['gv_玩家的晶体矿数'] >= price:
                result.append(Action('reserve', slot))
        for slot in board:
            card = state.board[slot]
            if not card.sale_protected and card.behavior != 'factory':
                result.append(Action('sell', slot))
            if p['gv_玩家的瓦斯数'] >= p['gv_玩家升级需要的瓦斯数'] and len(card.upgrades) < p['gv_卡牌的升级数量的当前上限']:
                result.append(Action('upgrade_card', slot))
        for slot in range(1, 7):
            template_id = state.shop[slot + 8]
            if template_id:
                result.append(Action('sell_reserve', slot))
                template = self.rules.templates[template_id]
                if template.identity != 10 and (len(board) < 7 or self._triple_possible(template_id) or template.identity == 3 and board):
                    result.append(Action('play', slot))
        return result

    def action_mask(self):
        result=[False]*len(self.actions)
        for action in self.legal_actions():result[self._action_ids[action]]=True
        return result

    def observe(self):
        return self.encoder.observe(self)

    def info(self):
        return dict(backend='handwritten-python', migration_complete=False, map_version=MAP_VERSION,
                    info_format_version=1, combat_simulated=False, other_players_simulated=False,
                    map_script_sha256=MAP_PROGRAM_SHA256, map_raw_sha256=MAP_SHA256, rule_fixes=list(APPLIED_FIXES),
                    reward_provided=False, fidelity='experimental_native_economy_not_engine_validated',
                    rules_fingerprint=self.rules.fingerprint, steps=self.state.steps,
                    round_scores=dict(self.state.round_scores), objective=self.objective(),
                    packs=list(self.state.packs), hero=self.state.hero,
                    hero_power_proxy="damage-durability-half-battery25-v2",
                    hero_combat_horizon=self.hero_combat_horizon)

    @property
    def _configuration(self):
        config = (self.fixed_packs, self.weights, self.scale, self.shaping,
                tuple(sorted(self.attribute_upgrades)), self.max_steps, self.hero, self.hero_pool, self.hero_combat_horizon)
        if self.interventions:
            config += (('interventions', self.interventions_hash),)
        if self.banned_cards:
            config += (('banned_cards', self.banned_cards),)
        if any(value != 1.0 for value in self.race_power_coefficients):
            config += (('race_power_coefficients', self.race_power_coefficients),)
        return config

    def get_state(self):
        if self.state is None:
            raise RuntimeError('Call reset first')
        return Snapshot(2, self.rules.fingerprint, self._configuration, clone_state(self.state),
                        self.pool.snapshot(), self.rng.getstate())

    def set_state(self, snapshot):
        if not isinstance(snapshot, Snapshot) or snapshot.format_version != 2:
            raise ValueError('Unknown native snapshot format')
        if snapshot.rule_fingerprint != self.rules.fingerprint or snapshot.configuration != self._configuration:
            raise ValueError('Snapshot rules/configuration mismatch')
        # Validate everything before mutating a live episode.
        state = clone_state(snapshot.state)
        if not isinstance(state, GameState) or state.hero not in (self.hero_pool or (self.hero,)):
            raise ValueError("Snapshot hero is outside the configured cohort")
        if (not isinstance(state, GameState) or not 1 <= state.round <= TRAINING_ROUNDS
                or not 0 <= state.steps <= self.max_steps
                or state.phase not in ('shop', 'shop_end', 'preparation')
                or state.done and (state.round != TRAINING_ROUNDS or TRAINING_ROUNDS not in state.round_scores)
                or len(state.shop) != 15 or len(state.shop_ids) != 15 or len(state.board) != 8):
            raise ValueError('Invalid snapshot episode state')
        if set(state.player) != set(self.rules.observation_defaults['player']):
            raise ValueError('Invalid snapshot player counters')
        if set(state.positions) != set(self.rules.observation_defaults['positions']):
            raise ValueError('Invalid snapshot position counters')
        for name, size in self.rules.schema['position_arrays']:
            if len(state.positions[name]) != size:
                raise ValueError('Invalid snapshot position dimensions')
        for template in state.shop:
            if template and (template not in self.rules.templates or template in self.banned_cards):
                raise ValueError('Unknown snapshot shop card')
        for slot, card in enumerate(state.board):
            if card and (not isinstance(card, Card) or card.template_id in self.banned_cards or card.location != slot or len(card.units) > 200
                         or len(card.custom) != 21 or any(unit.type not in self.rules.units for unit in card.units)):
                raise ValueError('Invalid snapshot board card')
        if len({choice.id for choice in state.choices}) != len(state.choices):
            raise ValueError('Duplicate snapshot choice ID')
        for choice in state.choices:
            if not isinstance(choice, CardChoice) or not 1 <= choice.id <= 30 or len(choice.rows) > 32:
                raise ValueError('Invalid snapshot choice')
            if any(value not in self.rules.templates or value in self.banned_cards for value in choice.templates):
                raise ValueError('Unknown snapshot choice card')
            for option in choice.rows:
                if not isinstance(option, ChoiceOption) or option.kind not in range(5):
                    raise ValueError('Unknown snapshot choice type')
                if option.kind in (1, 2) and (option.value not in self.rules.templates or option.value in self.banned_cards):
                    raise ValueError('Unknown snapshot card option')
                if option.kind in (3, 4) and str(option.value) not in self.rules.upgrades:
                    raise ValueError('Unknown snapshot upgrade option')
        from .validation import validate_state
        validate_state(state, self.rules)
        pool = CardPool(self.rules, state.packs, self.banned_cards, self.pool_copies)
        pool.restore(snapshot.pool)
        rng = random.Random()
        rng.setstate(snapshot.rng)
        self.state, self.pool, self.rng = state, pool, rng
        self.invalidate_step_scores()

    def _restore_state_unchecked(self, snapshot):
        """Internal search restore; retain graph isolation, pool order and RNG."""
        state = clone_state(snapshot.state)
        pool = copy.copy(self.pool)
        pool.packs = frozenset(state.packs)
        pool._restore_unchecked(snapshot.pool)
        rng = random.Random()
        rng.setstate(snapshot.rng)
        self.state, self.pool, self.rng = state, pool, rng
        self.invalidate_step_scores()

    def replay_state(self):
        return dict(seed=self.state.seed, actions=list(self.state.trace),
                    schema=self.rules.schema['hash'], backend='handwritten-python',
                    rules_fingerprint=self.rules.fingerprint, banned_cards=list(self.banned_cards),
                    interventions=self.interventions)

    def restore_replay(self, replay):
        from .interventions import normalize, fingerprint
        if fingerprint(normalize(replay.get('interventions'), self.rules)) != self.interventions_hash:
            raise ValueError('Replay intervention mismatch')
        if tuple(replay.get('banned_cards', ())) != self.banned_cards:
            raise ValueError('Replay banned-card configuration mismatch')
        if replay.get('backend') != 'handwritten-python' or replay.get('rules_fingerprint') != self.rules.fingerprint or replay['schema'] != self.rules.schema['hash']:
            raise ValueError('Replay backend/rules/schema mismatch')
        observation, _ = self.reset(replay['seed'])
        for action in replay['actions']:
            observation, _, _, _, _ = self.step(action)
        return observation

    def step(self, action):
        if not isinstance(action, Action):
            try:
                index = int(action)
            except (TypeError, ValueError, OverflowError) as error:
                raise InvalidAction('Invalid action ID') from error
            if not 0 <= index < len(self.actions):
                raise InvalidAction('Action ID out of range')
            action = self.actions[index]
        if action not in self.legal_actions():
            raise InvalidAction('Illegal action: ' + repr(action))
        # Interactive/replay callers may recover from a rejected operation.
        # Policy workers call _step directly and stop on failure instead.
        saved = self.get_state()
        try:
            return self._step(action)
        except BaseException:
            self.set_state(saved)
            raise

    def invalidate_step_scores(self):
        """Expire worker-owned scores after restore, rules changes or external edits."""
        self._score_generation = object()
        self._read_power_cache = None

    def _step(self, action, *, compute_reward=True, score_cache=None):
        scores = set(self.state.round_scores) if compute_reward else None
        previous = (
            score_cache is not None
            and score_cache.get('generation') is getattr(self, '_score_generation', None)
        )
        self.invalidate_step_scores()
        try:
            if previous:
                self._read_power_cache = score_cache['values']
            before = self.potential() if compute_reward and self.shaping else 0.
            self._read_power_cache = None
            self._apply(action)
            self.state.steps += 1
            if self.state.steps >= self.max_steps and not self.state.done:
                raise RuntimeError('Training episode exceeded max_steps before round 16')
            # Mutation never sees cached scores. An exclusive worker may carry
            # this read phase into the next action's pre-mutation potential.
            self._read_power_cache = {}
            observation = self.observe()
            reward = None
            if compute_reward:
                reward = sum(
                    self.late_score_weights[turn - 7] * value / self.scale
                    for turn, value in self.state.round_scores.items()
                    if 7 <= turn <= TRAINING_ROUNDS and turn not in scores
                )
                if self.shaping:
                    reward += self.potential() - before
                reward = float(reward)
            self.state.trace.append(self._action_ids[action])
            info = self.info()
            if score_cache is not None:
                score_cache.update(
                    generation=self._score_generation,
                    values=self._read_power_cache,
                )
            return observation, reward, self.state.done, False, info
        finally:
            self._read_power_cache = None

    def _require_empty_board(self, operation):
        if any(self.state.board):
            raise UnsupportedRule(operation + ' card event dispatch')

    @contextmanager
    def auxiliary_state(self):
        """The locked source clears live-card Pylon guards on restoration."""
        names = ('gv_StopAnyPylonEffect', 'gv_StopVoidPylonEffect')
        try:
            yield
        finally:
            self.state.player['gv_刚才卡牌单位变更_ui用'] = False
            for slot, card in enumerate(self.state.board):
                if card and card.template_id != 0:
                    for name in names:
                        self.state.positions[name][slot] = False

    def _enter_card(self, template_id, slot):
        if template_id in self.banned_cards:
            raise ValueError('Cannot deploy a banned card')
        self.events.ensure_supported(template_id)
        state, p = self.state, self.state.player
        if state.board[slot] is not None:
            raise ValueError('Card entry requires an empty slot')
        state.board[slot] = Card.from_template(self.rules.templates[template_id], slot)
        state.next_board_id += 1
        state.board[slot].instance_id = state.next_board_id
        p['gv_玩家的上一个新场上卡牌当时的位置'] = slot
        for name in ('gv_空降计数器', 'gv_献祭卡牌额外资源', 'gv_献祭生命值'):
            state.positions[name][slot] = 0
        self.events.emit(Event(EventKind.ENTER_PRE, slot))
        heroes.entered(self, slot)
        self.events.emit(Event(EventKind.ENTER_POST, slot))
        p['gv_是否需要重载挂件'] = True
        p['gv_反应堆额外生产已更新'] = False
        state.board[slot].units = [unit for unit in state.board[slot].units if unit.type != 'BlightbringerEgg']
        self.events.emit(Event(EventKind.SELF_ENTER, slot), slots=(slot,))
        state.operations['enter'] += 1

    def _hunter_discover(self, gold=False):
        # The map discards the first of three draws, offers the next two, then
        # returns the discarded copy AFTER removing the offered copies.
        for _ in range(2 if gold else 1):
            used = {choice.id for choice in self.state.choices}
            available = next((i for i in range(1, 31) if i not in used), 0)
            self.state.last_choice_id = available
            self.pool.prepare_discover(self.rng, minimum=1, maximum=1, excluded=67)
            discarded = self.pool.take_discover(1)
            options = tuple(template for template in (self.pool.take_discover(2), self.pool.take_discover(3)) if template > 0)
            self.pool.return_card(discarded)
            if available:
                self.state.choices.append(CardChoice(available, self.state.round, options,
                                                     'Param/Value/0DF0C961', row_memory=self.state.choice_memory.get(available, ())))
        self.state.player['gv_玩家已选择的卡牌'] = 0
        self.state.player['gv_玩家已选择的陈列商品'] = 0

    def _new_choice(self, title, *, linked=0, footer=''):
        used = {choice.id for choice in self.state.choices}
        available = next((i for i in range(1, 31) if i not in used), 0)
        self.state.last_choice_id = available
        choice = CardChoice(available, self.state.round, (), title, linked=linked, footer=footer)
        choice.row_memory = self.state.choice_memory.get(available, ())
        choice.role_index = self.events.active_role_index
        if available:
            self.state.choices.append(choice)
        return choice

    def discover_tier(self, tier, title='Param/Value/A9A13D2C'):
        self.state.player['gv_玩家已选择的卡牌'] = 0
        choice = self._new_choice(title)
        options = []
        for _ in range(3):
            if self.state.triple_draw_index == 3:
                self.state.triple_draw_index = 0
                self.pool.prepare_discover(self.rng, minimum=tier, maximum=tier)
            self.state.triple_draw_index += 1
            value = self.pool.take_discover(self.state.triple_draw_index)
            if value > 0:
                options.append(ChoiceOption(1, value, affected=1))
        choice.options = tuple(options)

    def _round_start_rewards(self):
        from .rewards import schedule
        while self.state.round_start_rewards:
            reward = self.state.round_start_rewards.pop()
            kind = reward.kind
            if kind == 'greedy':
                template, remaining, serial = self.state.greedy_data[reward.payload]
                if remaining <= 0:
                    self.state.player['gv_贪得无厌触发次数'] += 1
                    self._receive_card(template)
                    self.state.greedy_data.pop(reward.payload)
                    self.state.reward_indices.append(reward.payload)
                else:
                    schedule(self, '结束', kind, reward.payload)
                self.state.reward_indices.append(reward.index)
                self.state.player['gv_玩家已经存在的回合开始奖励字符串数量'] -= 1
                continue
            if kind != 'dehaka_discover':
                raise UnsupportedRule('scheduled reward: ' + kind)
            choice = self._new_choice('Param/Value/D11AAE7A')
            options = [self._conditional_discover() for _ in range(4)]
            choice.options = tuple(ChoiceOption(1, value, affected=1) for value in options if value > 0)
            if self.state.choices and self.state.choices[0].visible:
                self.state.player['gv_玩家已选择的卡牌'] = 0
                self.state.player['gv_玩家已选择的陈列商品'] = 0
            self.state.reward_indices.append(reward.index)
            self.state.player['gv_玩家已经存在的回合开始奖励字符串数量'] -= 1

    def _conditional_discover(self):
        state = self.state
        if state.conditional_discover_count >= 4:
            state.conditional_discover_count = 0
        state.conditional_discover_count += 1
        seen = state.conditional_discover_templates[1:state.conditional_discover_count + 1]
        candidates = [i for i, template in self.rules.templates.items()
                      if i not in self.banned_cards and 1 <= template.tier <= 4 and template.subtype == 2
                      and template.identity not in (0, 1, 2, 3) and template.pack != 8 and i not in seen]
        if not candidates:
            candidates = [i for i, template in self.rules.templates.items()
                          if i not in self.banned_cards and template.identity not in (2, 3) and i not in seen]
        if not candidates:
            return 0
        result = candidates[self.rng.randint(1, len(candidates)) - 1]
        state.conditional_discover_templates[state.conditional_discover_count] = result
        return result

    def _round_end_rewards(self):
        from .rewards import schedule
        while self.state.round_end_rewards:
            reward = self.state.round_end_rewards.pop()
            kind = reward.kind
            if kind != 'greedy':
                raise UnsupportedRule('scheduled end reward: ' + kind)
            template, remaining, serial = self.state.greedy_data[reward.payload]
            self.state.greedy_data[reward.payload] = (template, remaining - 1, serial)
            schedule(self, '开始', kind, reward.payload)
            self.state.reward_indices.append(reward.index)
            self.state.player['gv_玩家已经存在的回合结束奖励字符串数量'] -= 1

    def _start_position_selection(self, mode, custom_slots=(), excluded_race=None):
        """Foreground selector; it suspends an existing effect target."""
        buttons = [0] * 8
        if mode == 0:
            for slot in range(1, 8):
                buttons[slot] = int(not custom_slots or slot in custom_slots)
        elif mode in (1, 5):
            for slot in range(1, 8):
                card = self.state.board[slot]
                buttons[slot] = int(bool(card) and (mode == 1 or card.race != excluded_race))
        elif mode in (2, 3):
            contiguous = True
            for slot in (range(7, 0, -1) if mode == 2 else range(1, 8)):
                contiguous = contiguous and self.state.board[slot] is not None
                buttons[slot] = 2 if contiguous else 1
        elif mode == 4:
            return False  # This source branch generates no buttons.
        else:
            raise ValueError('Unknown position selection mode')
        if not any(buttons):
            return False
        self.state.selection = PositionSelection(tuple(buttons))
        self.state.selection_slots = tuple(i for i in range(1, 8) if buttons[i])
        self.state.player['gv_选择场上位置中'] = True
        return True

    def _start_target(self, request):
        if not isinstance(request, TargetRequest):
            raise TypeError('Typed target request required')
        from .targets import eligible
        slots = tuple(i for i in range(1, 8) if self.state.board[i] and i != request.origin and eligible(self, request, i))
        if not slots:
            return False
        if self.state.target:
            if len(self.state.target_queue) < 50:
                self.state.target_queue.append(request)
                self.state.player['gv_应用效果触发器数量'] = len(self.state.target_queue)
            self.state.player['gv_效果排除数量'] = 0
            return False
        self.state.target, self.state.target_slots = request, slots
        self.state.player['gv_效果发起卡'] = request.origin
        self.state.player['gv_效果排除数量'] = 0
        self.state.player['gv_应用效果中'] = True
        return True

    def _finish_target(self, slot=None):
        request = self.state.target
        if slot is not None:
            self.state.player['gv_效果应用卡'] = slot
            if request.kind is TargetKind.CHANGE_RACE:
                old_race = self.state.board[slot].race
                candidates = []
                for race in range(4):
                    if race != old_race:
                        candidates.append(race)
                        index = self.rng.randint(1, len(candidates)) - 1
                        candidates[-1], candidates[index] = candidates[index], candidates[-1]
                self.state.random_candidates = candidates
                self.state.board[slot].race = candidates[0]
            elif request.kind is TargetKind.ADD_PYLONS:
                from .mechanics import award, golden
                origin = self.state.board[request.origin] or self.state.retired_cards.get(request.origin)
                count = 4 if golden(origin) else 2
                award(self, (slot,), (('Pylon', count),))
            else:
                from .targets import finish
                finish(self, request, slot)
        self.state.target = None
        self.state.target_slots = ()
        p = self.state.player
        for name in ('gv_效果应用卡', 'gv_效果发起卡', 'gv_玩家已选择的卡牌', 'gv_玩家已选择的陈列商品', 'gv_效果排除数量'):
            p[name] = 0
        p['gv_应用效果中'] = False
        while self.state.target_queue and self.state.target is None:
            next_request = self.state.target_queue.pop(0)
            p['gv_应用效果触发器数量'] = len(self.state.target_queue)
            self._start_target(next_request)

    def _begin_deployment(self, template, shop_slot=-1):
        from .mechanics import TARGETED
        target = self.rules.templates[template]
        if target.identity != 3 and template not in TARGETED and self.state.hero != "收割者":
            return False
        p = self.state.player
        p['gv_当前定点部署的商店位置索引'] = shop_slot
        if shop_slot != -1:
            p['gv_定点部署id核实'] = self.state.shop_ids[shop_slot]
        if target.identity == 3 and not any(self.state.board):
            # An unsuccessful auxiliary deployment leaves the reserved card
            # selected and untouched. It must never enter as a normal card.
            p['gv_当前定点部署的商店位置索引'] = -1
            return True
        p['gv_部署卡牌模板索引'] = template
        p['gv_定点部署中'] = True
        p['gv_上一次定点部署的商品的id'] = p['gv_定点部署id核实']
        self._start_position_selection(1 if target.identity == 3 else 2)
        self.state.selection = PositionSelection(self.state.selection.buttons, 'deploy', template, shop_slot)
        return True

    def _deploy(self, selection, slot):
        p, state = self.state.player, self.state
        # The map protects a replacement good while an older deployment
        # is pending. -1 is its explicit 'do not check identity' sentinel.
        expected_id = p['gv_定点部署id核实']
        if (selection.shop_slot != -1 and (expected_id == -1
                or state.shop_ids[selection.shop_slot] == expected_id)):
            self._clear_good(selection.shop_slot, return_to_pool=False)
        template = self.rules.templates[selection.template]
        if template.identity == 3:
            from .auxiliary import deploy
            deploy(self, selection.template, slot)
        elif not all(state.board[1:8]):
            # Map gf_执行定点部署 rechecks capacity when the choice resolves.
            # If a round-start effect filled the last slot, consume the card
            # without entering it or returning it to the pool, then clean up.
            from .mechanics import deployment_moves
            for source, target in deployment_moves(state.board, slot):
                old_units2 = False  # Source movement omits lv_units2.
                state.board[target], state.board[source] = state.board[source], None
                state.board[target].location = target
                state.board[target].units2 = old_units2
                # A pending effect follows its cards when deployment shifts them.
                if state.target:
                    if state.target.origin == source:
                        state.target = replace(state.target, origin=target)
                        p['gv_效果发起卡'] = target
                    state.target_slots = tuple(target if i == source else i for i in state.target_slots)
                state.target_queue = [replace(request, origin=target) if request.origin == source else request
                                      for request in state.target_queue]
                for name in ('gv_献祭卡牌额外资源', 'gv_献祭生命值'):
                    state.positions[name][target] = state.positions[name][source]
            self._enter_card(selection.template, slot)
        if 1 <= selection.shop_slot <= 8:
            p['gv_玩家已选择的陈列商品'] = 0
        p['gv_定点部署中'] = False
        p['gv_当前定点部署的商店位置索引'] = -1
        p['gv_辅助卡强制进场'] = False

    def _triple(self, template_id):
        from .upgrades import eligible
        slots = [i for i, card in enumerate(self.state.board) if card and card.template_id == template_id and not card.gold]
        if len(slots) < (1 if self.state.hero=='爆虫' else 2):
            raise UnsupportedRule('projection-assisted triple', template_id)
        first, second = slots[0], slots[1] if len(slots)>1 else 0
        card = self.state.board[first]
        consumed = self.state.board[second] if second else Card(0,'',0,3,5,0,[],[],'')
        p = self.state.player
        p['gv_玩家三连次数'] += 1
        self.state.operations['triple'] += 1
        p['gv_要添加效果的目标卡牌索引'] = first
        card.gold, card.units2 = True, True
        card.sale_protected |= consumed.sale_protected
        card.evolved3 |= consumed.evolved3
        card.units += copy.deepcopy([unit for unit in consumed.units if unit.type != 'Beacon_TerranSmall'])[:200 - len(card.units)]
        card.tier = max(card.tier, consumed.tier)
        card.custom = [0] * 21
        for index in (2, 3, 4):
            setattr(card, 'custom' + str(index), getattr(card, 'custom' + str(index)) + getattr(consumed, 'custom' + str(index)))
        card.custom6 = max(card.custom6, consumed.custom6)
        card.unit_type3 |= consumed.unit_type3
        card.effect_text = self.rules.templates[template_id].data['lv_specialString']
        from .state import CardRules
        card.rules = (CardRules(template_id),)
        card.war_pig_warps = 0
        card.dark_container = False
        for name in ('gv_献祭卡牌额外资源', 'gv_献祭生命值'):
            self.state.positions[name][first] += self.state.positions[name][second]
            self.state.positions[name][second] = 0
        for upgrade in consumed.upgrades:
            if len(card.upgrades) >= p['gv_卡牌的升级数量的当前上限']:
                break
            if eligible(self, card, upgrade):
                card.upgrades.append(upgrade)
        if second:
            self.state.board[second] = None
            from .mechanics import lost_card
            lost_card(self, second, consumed)
            self.state.positions['gv_空降计数器'][second] = 0
        card.units2 = False
        from .production import fix_addons
        fix_addons(self, first)
        if 1 in card.upgrades:
            from .upgrades import sacrifice
            sacrifice(self, first)
        choice = self._new_choice('Param/Value/59057831')
        options = []
        tier = min(6, p['gv_玩家的酒馆等级'] + 1)
        if self.state.hero == '飓风':
            self.pool.prepare_discover(self.rng, minimum=tier, maximum=tier, race=card.race)
        for _ in range(3):
            if self.state.hero == '飓风':
                value = self.pool.take_discover(_ + 1)
            else:
                if self.state.triple_draw_index == 3:
                    self.state.triple_draw_index = 0
                    self.pool.prepare_discover(self.rng, minimum=tier, maximum=tier)
                self.state.triple_draw_index += 1
                value = self.pool.take_discover(self.state.triple_draw_index)
            if value > 0:
                options.append(ChoiceOption(1, value, affected=1))
        if len(card.upgrades) < p['gv_卡牌的升级数量的当前上限']:
            candidates = []
            for upgrade in range(4, 10):
                buff = self.rules.upgrades[str(upgrade)]['lv_升级BUFF']
                if not any(self.rules.upgrades[str(value)]['lv_升级BUFF'] == buff for value in card.upgrades):
                    candidates.append(upgrade)
                    index = self.rng.randint(1, len(candidates)) - 1
                    candidates[-1], candidates[index] = candidates[index], candidates[-1]
            if not candidates:
                for upgrade in range(4, 10):
                    if not self.rules.upgrades[str(upgrade)]['lv_不可叠加']:
                        candidates.append(upgrade)
                        index = self.rng.randint(1, len(candidates)) - 1
                        candidates[-1], candidates[index] = candidates[index], candidates[-1]
            options.append(ChoiceOption(4, candidates[0], card.instance_id))
            self.state.random_candidates = candidates
        choice.options = tuple(options)
        p['gv_是否需要重载挂件'] = True
        p['gv_反应堆额外生产已更新'] = False
        self.events.emit(Event(EventKind.SELF_ENTER, first), slots=(first,))
        self.events.emit(Event(EventKind.TRIPLE_ANY, first))
        from .heroes_second import tripled
        tripled(self)
        if self.state.hero=='爆虫':
            p['gv_玩家的晶体矿上限']=max(0,p['gv_玩家的晶体矿上限']-3)

    def _choose_card(self, index):
        state, p = self.state, self.state.player
        choice = state.choices[0]
        option = choice.rows[index - 1]
        template = option.value
        choice.selected = index
        state.choice_trigger = dict(player=1, linked=choice.linked, linked2=choice.linked2,
                                    value=template, value_string=option.value_string, index=index,
                                    count=len(choice.rows))
        if option.kind == 4:
            from .upgrades import add
            for slot in range(1, 8):
                card = state.board[slot]
                if card and card.instance_id == option.affected:
                    add(self, slot, template)
                    if option.boolean:
                        p['gv_玩家已选择的卡牌'] = slot
                        p['gv_玩家已选择的陈列商品'] = 0
                    break
        elif option.kind == 1:
            self._receive_card(template)
        elif option.kind in (0, 2, 3):
            pass  # Displayed upgrade; only the explicit choice callback applies it.
        else:
            raise UnsupportedRule('choice type: ' + str(option.kind))
        if choice.purpose.startswith('hero_'):
            heroes.choose(self, choice, option)
        if choice.purpose in ('remove_upgrade', 'remove_upgrade_gold'):
            card = state.board[choice.linked]
            if card and template in card.upgrades:
                card.upgrades.remove(template)
            self.change_gas(2 if choice.purpose == 'remove_upgrade_gold' else 1)
        elif choice.purpose == 'greedy':
            from .rewards import allocate, schedule
            state.greedy_serial += 1
            index = allocate(self)
            state.greedy_data[index] = (template, 2, state.greedy_serial)
            schedule(self, '结束', 'greedy', index)
        elif choice.purpose == 'card_variant':
            from .choices import complete
            complete(self, choice, option)
        elif choice.purpose == 'scorched_earth' and option.value:
            if option.value_string == '1':
                from .mechanics import adjacent, remove_card
                for target in adjacent(self, choice.linked):
                    remove_card(self, target)
                    self.change_minerals(3)
            # The source includes shop slot 8 as well as reserved slots 9..14.
            for target in range(8, 15):
                template = state.shop[target]
                if template and self.rules.templates[template].identity != 3:
                    self._clear_good(target, return_to_pool=True)
                    p['gv_玩家已选择的陈列商品'] = 0
                    self.change_minerals(3)
        self._close_choice(choice)

        from .heroes_fourth import after_choice
        after_choice(self)

    def _receive_card(self, template):
        # Map gf_塞给玩家一张卡 returns before changing any state for IDs <= 0.
        if template <= 0:
            return
        if template in self.banned_cards:
            raise ValueError('Cannot receive a banned card')
        state, p = self.state, self.state.player
        p['gv_玩家已选择的卡牌'] = 0
        target = next((i for i in range(9, 15) if not state.shop[i]), None)
        if target is not None:
            self._set_good(target, template)
        elif all(state.board[1:]):
            self.pool.return_card(template)
        else:
            if self._triple_possible(template):
                self._triple(template)
            else:
                from .mechanics import TARGETED
                if template in TARGETED or self.rules.templates[template].identity == 3 or self.state.hero == "收割者":
                    p['gv_定点部署id核实'] = 0
                    self._begin_deployment(template)
                else:
                    slot = next(i for i in range(1, 8) if state.board[i] is None)
                    self._enter_card(template, slot)

    def _close_choice(self, choice):
        if choice.return_unselected:
            for index, option in enumerate(choice.rows, 1):
                if option.kind == 2 or option.kind == 1 and index != choice.selected:
                    self.pool.return_card(option.value)
        memory = list(choice.row_memory)
        rows = choice.rows
        memory[:len(rows)] = rows
        self.state.choice_memory[choice.id] = tuple(memory)
        self.state.choices.remove(choice)

    def _hero_discount(self, template, shop_slot=None):
        return heroes.purchase_discount(self, template, shop_slot)

    def purchase_price(self, template, *, triple=False, shop_slot=None):
        """One quote for policy observations, legal masks and actual payment."""
        field = ('gv_玩家目前三连价格每次购买完之后就恢复为3' if triple
                 else 'gv_玩家目前卡牌价格不包括三连每次购买完之后就恢复为3')
        return max(0, self.state.player[field] - self._hero_discount(template, shop_slot))

    def _apply(self, action):
        if action.kind == "hero_skill":
            heroes.activate(self)
            return
        if action.kind == "position" and self.state.hero_state.get("stage"):
            heroes.select(self, action.index)
            return
        store_triple = action.kind == 'buy' and self._triple_possible(self.state.shop[action.index])
        purchased_template = self.state.shop[action.index] if action.kind in ('buy', 'reserve') else 0
        pending_core = (self.state.selection if self.state.hero == '母舰核心' and action.kind == 'position'
                        and self.state.selection and self.state.selection.purpose == 'deploy' else None)
        discount_applied = any(self.state.player[key] > 0 for key in (
            'gv_玩家目前三连价格每次购买完之后就恢复为3', 'gv_玩家目前卡牌价格不包括三连每次购买完之后就恢复为3'))
        self._apply_ordinary(action)
        if action.kind in ("buy", "reserve"):
            if self.state.hero == '母舰核心':
                pending = self.state.selection
                if not (pending and pending.shop_slot == action.index and pending.template == purchased_template):
                    from .heroes_fifth import purchased
                    purchased(self, action.index, purchased_template)
            heroes.bought(self, store_triple)
            from .heroes_fourth import purchased
            purchased(self, purchased_template, discount_applied)
        elif pending_core:
            from .heroes_fifth import purchased
            purchased(self, pending_core.shop_slot, pending_core.template)

    def _apply_ordinary(self, action):
        p, state = self.state.player, self.state
        if action.kind == 'freeze':
            p['gv_陈列商品被锁定'] = not p['gv_陈列商品被锁定']
        elif action.kind == 'refresh':
            self.events.ensure_supported()
            p['gv_陈列商品被锁定'] = False
            price = p['gv_玩家主动刷新陈列商品需要晶体矿数']
            if p['gv_玩家免费刷新次数'] > 0:
                self.change_refreshes(-1, False)
            elif price:
                p['gv_玩家的晶体矿数'] -= price
            self.events.emit(Event(EventKind.REFRESH_PRE))
            heroes.refreshed(self)
            self._deal_shop()
            self.events.emit(Event(EventKind.REFRESH_POST))
            p['gv_玩家尝试刷新酒馆次数'] += 1
            state.operations['refresh'] += 1
        elif action.kind == 'upgrade_tavern':
            self.events.ensure_supported()
            previous = p['gv_玩家的升级费用']
            p['gv_玩家的晶体矿数'] -= previous
            p['gv_玩家的酒馆等级'] += 1
            p['gv_玩家上次的升级费用'] = previous
            if p['gv_玩家的酒馆等级'] <= 5:
                p['gv_玩家的升级费用'] = (5, 7, 8, 9, 11)[p['gv_玩家的酒馆等级'] - 1]
            p['gv_玩家尝试升级酒馆次数'] += 1
            self.events.emit(Event(EventKind.TAVERN_UPGRADE))
            from .heroes_fourth import extra_upgraded
            extra_upgraded(self)
            heroes.upgraded(self)
        elif action.kind == 'end_turn':
            self.events.ensure_supported()
            state.phase = 'shop_end'
            heroes.round_end(self)
            self._round_end_rewards()
            from .heroes_fourth import extra_round_end, round_end as fourth_round_end
            extra_round_end(self)
            self.events.emit(Event(EventKind.ROUND_END))
            fourth_round_end(self)
            self._record_round_score()
            if state.round == TRAINING_ROUNDS:
                state.done = True
                return
            self.change_refreshes(-p['gv_玩家免费刷新次数之中仅限本回合的部分'])
            for card in state.board:
                if card:
                    card.custom4 = 0
            p['gv_玩家的晶体矿上限'] = min(10, p['gv_玩家的晶体矿上限'] + 1)
            p['gv_玩家的晶体矿数'] = p['gv_玩家的晶体矿上限']
            if p['gv_玩家的瓦斯数'] < p['gv_玩家的瓦斯上限']:
                self.change_gas(max(0, p['gv_玩家每回合瓦斯补充数']))
            state.round += 1
            state.phase = 'preparation'
            from .heroes_fourth import prepare as fourth_prepare
            fourth_prepare(self)
            from .heroes_sixth import prepare as sixth_prepare
            sixth_prepare(self)
            if p['gv_玩家的升级费用'] >= 1:
                p['gv_玩家的升级费用'] -= 1
            self._deal_shop()
            p['gv_陈列商品被锁定'] = False
            p['gv_反应堆额外生产已更新'] = True
            state.phase = 'shop'
            state.previous_operations = dict(state.operations)
            state.operations = dict(refresh=0, enter=0, sell=0, triple=0)
            p['gv_奖励触发器_死亡之握已经记录过首张卡牌'] = False
            p['gv_虫后蟑螂变化总数'] = 0
            from .heroes_third import round_start_income
            round_start_income(self)
            self._round_start_rewards()
            state.highest_hatched = None
            p['gv_当前回合已出售首张具有英雄单位的卡牌'] = False
            p['gv_沃菲尔德触发次数'] = 0
            p['gv_奖励触发器_死亡之握已经记录过首张卡牌'] = False
            state.temporary_units = []
            p['gv_玩家利用的临时卡牌数量'] = 0
            heroes.round_start(self)
            self.events.emit(Event(EventKind.ROUND_START))
            from .heroes_fourth import round_start as fourth_round_start
            fourth_round_start(self)
            p['gv_本回合夺取发生次数'] = 0
        elif action.kind == 'reserve':
            self.events.ensure_supported()
            template_id = state.shop[action.index]
            target = next(i for i in range(9, 15) if not state.shop[i])
            p['gv_玩家的晶体矿数'] -= self.purchase_price(template_id, shop_slot=action.index)
            p['gv_玩家目前卡牌价格不包括三连每次购买完之后就恢复为3'] = 3
            p['gv_玩家目前三连价格每次购买完之后就恢复为3'] = 3
            p['gv_玩家购买状态1购买2暂存3三连'] = 2
            self._set_good(target, template_id)
            self._clear_good(action.index, return_to_pool=False)
            p['gv_玩家已选择的卡牌'] = p['gv_玩家已选择的陈列商品'] = 0
            p['gv_陈列商品被锁定'] = any(state.shop[i] for i in range(1, 9)) if p['gv_陈列商品被锁定'] else False
        elif action.kind == 'sell_reserve':
            self.events.ensure_supported()
            slot = action.index + 8
            template = self.rules.templates[state.shop[slot]]
            if template.identity == 10:
                raise UnsupportedRule('reserve support sale special effect', template.id)
            if template.identity not in (3, 9):
                p['gv_玩家的晶体矿数'] += p['gv_玩家出售暂存卡牌获得晶体矿']
            if template.id == 67:
                self._hunter_discover()
            from .heroes_sixth import sold_template
            sold_template(self,template.id)
            self._clear_good(slot, return_to_pool=True)
            p['gv_玩家已选择的卡牌'] = p['gv_玩家已选择的陈列商品'] = 0
        elif action.kind in ('buy', 'play'):
            shop_slot = action.index if action.kind == 'buy' else action.index + 8
            template_id = state.shop[shop_slot]
            self.events.ensure_supported(template_id)
            triple = self._triple_possible(template_id)
            p['gv_玩家已选择的卡牌'] = 0
            p['gv_玩家已选择的陈列商品'] = shop_slot
            if action.kind == 'buy':
                p['gv_玩家的晶体矿数'] -= self.purchase_price(template_id, triple=triple, shop_slot=shop_slot)
                p['gv_玩家购买状态1购买2暂存3三连'] = 3 if triple else 1
                p['gv_玩家目前卡牌价格不包括三连每次购买完之后就恢复为3'] = 3
                p['gv_玩家目前三连价格每次购买完之后就恢复为3'] = 3
            if triple:
                if action.kind == 'buy':
                    self._clear_good(shop_slot, return_to_pool=False)
                self._triple(template_id)
                if action.kind == 'play':
                    self._clear_good(shop_slot, return_to_pool=False)
            elif self._begin_deployment(template_id, shop_slot):
                if action.kind == 'buy':
                    self._clear_good(shop_slot, return_to_pool=False)
                    if p['gv_陈列商品被锁定']:
                        p['gv_陈列商品被锁定'] = any(state.shop[i] for i in range(1, 9))
                return
            else:
                slot = next(i for i in range(1, 8) if state.board[i] is None)
                self._clear_good(shop_slot, return_to_pool=False)
                self._enter_card(template_id, slot)
            p['gv_玩家已选择的陈列商品'] = 0
            if action.kind == 'buy' and p['gv_陈列商品被锁定']:
                p['gv_陈列商品被锁定'] = any(state.shop[i] for i in range(1, 9))
        elif action.kind == 'sell':
            self.events.ensure_supported()
            slot = action.index
            card = state.board[slot]
            if card.behavior == 'factory':
                state.board[slot] = None
                p['gv_玩家已选择的卡牌'] = p['gv_玩家正在出售的卡牌'] = 0
                p['gv_是否需要重载挂件'], p['gv_反应堆额外生产已更新'] = True, False
                return
            heroes.sold(self, card)
            hunter = card.template_id == 67 and card.behavior == 'template'
            p['gv_玩家已选择的卡牌'] = slot
            p['gv_玩家已选择的陈列商品'] = 0
            p['gv_玩家正在出售的卡牌'] = slot
            if not hunter and card.identity not in (3, 9):
                p['gv_玩家的晶体矿数'] += p['gv_玩家出售上场卡牌的晶体矿数']
            if not hunter and card.identity != 9:
                if 0 < card.template_id < 1000:
                    p['gv_本局游戏出售卡牌数量'] += 1
                state.operations['sell'] += 1
                from .mechanics import lost_card
                lost_card(self, slot, card)
            state.board[slot] = None
            for _ in range(3 if card.gold and card.identity != 8 else 1):
                self.pool.return_card(card.template_id)
            from .upgrades import sale_self, sale_any
            with self.auxiliary_state():
                sale_self(self, slot, card)
                from .mechanics import adjacent
                from .events import grant_units
                receivers = adjacent(self, slot, 2)
                voids = sum(unit.type == 'VoidPylon' for unit in card.units)
                if receivers and voids:
                    grant_units(self, receivers[0], 'VoidPylon', voids)
                if card.identity != 9 and any(self.rules.unit_filters.heroic[unit.type] for unit in card.units):
                    p['gv_当前回合已出售首张具有英雄单位的卡牌'] = True
                self.events.emit(Event(EventKind.SELF_SELL_PRE, slot, card), slots=(slot,))
            if not hunter and card.identity != 9:
                with self.auxiliary_state():
                    self.events.emit(Event(EventKind.SELL_PRE, slot, card))
                    sale_any(self, card)
                    self.events.emit(Event(EventKind.SELL_POST, slot, card))
            if card.behavior == 'miner':
                self.change_minerals(2)
            elif hunter:
                self._hunter_discover(card.gold and card.identity != 8)
            else:
                self.events.emit(Event(EventKind.SELF_SELL_POST, slot, card), slots=(slot,))
            from .heroes_sixth import sold_post
            sold_post(self,card)
            p['gv_玩家已选择的卡牌'] = 0
            p['gv_玩家正在出售的卡牌'] = 0
            p['gv_是否需要重载挂件'] = True
            p['gv_反应堆额外生产已更新'] = False
        elif action.kind == 'choose':
            self._choose_card(action.index)
        elif action.kind == 'upgrade_card':
            self.events.ensure_supported()
            from .upgrades import draw_options
            p['gv_玩家已选择的卡牌'] = action.index
            p['gv_玩家已选择的陈列商品'] = 0
            self.change_gas(-p['gv_玩家升级需要的瓦斯数'])
            p['gv_要添加效果的目标卡牌索引'] = action.index
            from .heroes_fourth import upgrade_options
            options = upgrade_options(self, action.index) or draw_options(self, action.index)
            choice = self._new_choice('Param/Value/F7E43470',
                                      linked=state.board[action.index].instance_id, footer='decline_upgrade')
            choice.options = options
            p['gv_玩家已选择的卡牌'] = 0
        elif action.kind == 'choice_button':
            if state.target:
                self._finish_target()
                return
            choice = state.choices[0]
            if choice.footer == 'hero_medivac_decline':
                from .heroes_sixth import decline
                decline(self,choice)
                self._close_choice(choice)
                return
            if choice.footer == 'hero_evolution_refresh' and action.index != 2:
                from .heroes_third import refresh_evolution
                refresh_evolution(self, choice)
                return
            if choice.footer == 'hero_cancel' and action.index != 2:
                from .heroes_fifth import cancel
                cancel(self, choice)
                self._close_choice(choice)
                return
            if choice.footer != 'decline_upgrade' or action.index == 2:
                raise UnsupportedRule('choice footer')
            state.choice_trigger = dict(player=1, linked=choice.linked, linked2=choice.linked2)
            self.change_gas(1)
            from .heroes_fifth import decline_upgrade
            decline_upgrade(self)
            p['gv_玩家已选择的卡牌'] = next((slot for slot, card in enumerate(state.board)
                                                   if card and card.instance_id == choice.linked), 0)
            p['gv_玩家已选择的陈列商品'] = 0
            self._close_choice(choice)
        elif action.kind == 'position':
            if state.selection:
                selection = state.selection
                p['gv_chosen_position'] = action.index
                state.selection = None
                state.selection_slots = ()
                if selection.purpose == 'deploy':
                    self._deploy(selection, action.index)
                elif selection.purpose != 'none':
                    raise UnsupportedRule('position purpose: ' + selection.purpose)
                p['gv_选择场上位置中'] = False
            elif state.target:
                self._finish_target(action.index)
            else:
                raise InvalidAction('No position selector')
        else:
            raise UnsupportedRule(action.kind)
