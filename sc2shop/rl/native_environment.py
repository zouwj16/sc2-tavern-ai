"""Training interface over the accepted handwritten environment.

Keep the existing feature schema while versioning training turn budgets and
legal-mask corrections separately. Historical replays require an audited copy.
"""
from sc2shop.rounds import TRAINING_ROUNDS, score_weights
from dataclasses import dataclass
import math
from ..native.buff_concentration import BONUSES, EXCLUDED, PROTOCOL as CONCENTRATION_PROTOCOL
from ..native.environment import NativeEconomy
from ..native.state import Action, Snapshot
from ..native.reward_defaults import POWER_FLOOR_PENALTY_COEFFICIENT


@dataclass(frozen=True)
class TrainingSnapshot:
    native: Snapshot
    turn_steps: int
    forced_turns: int
    last_forced: bool
    format_version: int = 1


@dataclass(frozen=True)
class EntryRewardSnapshot:
    training: TrainingSnapshot
    rewarded_templates: tuple
    format_version: int = 1


@dataclass(frozen=True)
class TavernRewardSnapshot:
    training: object
    tavern_bonus: float
    round_tavern_levels: tuple
    format_version: int = 1


@dataclass(frozen=True)
class FreezeCommitmentSnapshot:
    training: object
    shop_ids: tuple
    created: int
    fulfilled: int
    unavailable: int
    format_version: int = 1


@dataclass(frozen=True)
class PowerScoringSnapshot:
    training: object
    round_base_scores: tuple
    format_version: int = 1


@dataclass(frozen=True)
class PowerFloorSnapshot:
    training: object
    records: tuple
    format_version: int = 1


class NativeTrainingEnv(NativeEconomy):
    def __init__(self, *, turn_action_limit=200, auxiliary_target_mask=True,
                 action_hygiene=False, freeze_end_turn=False, early_score_weight=0., round_score_weights=None,
                 protoss_t6_entry_bonus=0., early_tavern_bonuses=(.25, .25, .25),
                 early_tavern_full_rounds=None, early_tavern_fade_rounds=4,
                 freeze_purchase_commitment=False, power_scoring_v7=False, power_auras_v8=False, observation_encoding='structured-v2', **options):
        if options.get('hero'):
            from ..native.heroes import supported_names
            supported_names(options)
        if observation_encoding != 'structured-v2':
            raise ValueError('Unsupported observation encoding: ' + str(observation_encoding))
        self.observation_encoding = observation_encoding
        if type(power_scoring_v7) is not bool:
            raise ValueError("power_scoring_v7 must be boolean")
        self.power_scoring_v7 = power_scoring_v7
        if type(power_auras_v8) is not bool or power_auras_v8 and not power_scoring_v7:
            raise ValueError('power_auras_v8 requires power_scoring_v7')
        self.power_auras_v8 = power_auras_v8
        self.round_base_scores = {}
        self.round_power_floor_thresholds = (0.,) * TRAINING_ROUNDS
        self.power_floor_penalty_coefficient = POWER_FLOOR_PENALTY_COEFFICIENT
        self.power_floor_enabled = False
        self.round_power_floor_records = {}
        if type(turn_action_limit) is not int or turn_action_limit < 0:
            raise ValueError('turn_action_limit must be a nonnegative integer')
        if type(auxiliary_target_mask) is not bool:
            raise ValueError('auxiliary_target_mask must be boolean')
        if type(action_hygiene) is not bool:
            raise ValueError('action_hygiene must be boolean')
        if not math.isfinite(early_score_weight) or early_score_weight < 0:
            raise ValueError('early_score_weight must be finite and nonnegative')
        self.action_hygiene = action_hygiene
        if type(freeze_end_turn) is not bool:
            raise ValueError('freeze_end_turn must be boolean')
        self.freeze_end_turn = freeze_end_turn
        if type(freeze_purchase_commitment) is not bool or freeze_purchase_commitment and not action_hygiene:
            raise ValueError('freeze_purchase_commitment requires action_hygiene')
        self.freeze_purchase_commitment = freeze_purchase_commitment
        self.committed_shop_ids = set()
        self.commitments_created = self.commitments_fulfilled = self.commitments_unavailable = 0
        self.early_score_weight = float(early_score_weight)
        if not math.isfinite(protoss_t6_entry_bonus) or protoss_t6_entry_bonus < 0:
            raise ValueError('protoss_t6_entry_bonus must be finite and nonnegative')
        self.protoss_t6_entry_bonus = float(protoss_t6_entry_bonus)
        self.rewarded_entry_templates = set()
        self.tavern_reward_protocol = early_tavern_bonuses is not None
        self.early_tavern_bonuses = tuple(float(x) for x in ((0., 0., 0.) if early_tavern_bonuses is None else early_tavern_bonuses))
        self.early_tavern_full_rounds = tuple((6, 10, 12) if early_tavern_full_rounds is None else early_tavern_full_rounds)
        self.early_tavern_fade_rounds = early_tavern_fade_rounds
        if (len(self.early_tavern_bonuses) != 3
                or any(not math.isfinite(x) or x < 0 for x in self.early_tavern_bonuses)
                or len(self.early_tavern_full_rounds) != 3
                or any(type(x) is not int or not 1 <= x <= TRAINING_ROUNDS for x in self.early_tavern_full_rounds)
                or type(early_tavern_fade_rounds) is not int or early_tavern_fade_rounds < 1):
            raise ValueError('Invalid early tavern reward schedule')
        self.tavern_bonus = 0.
        self.round_tavern_levels = {}
        self.round_score_weights = None if round_score_weights is None else tuple(score_weights(round_score_weights))
        if self.round_score_weights is not None:
            if self.early_score_weight:
                raise ValueError('early_score_weight must be zero with explicit round weights')
        options.setdefault('max_steps', 10000)
        self.turn_action_limit = turn_action_limit
        self.auxiliary_target_mask = auxiliary_target_mask
        self.turn_steps = self.forced_turns = 0
        self.last_forced = False
        super().__init__(**options)
        self._training_schema = self.encoder.schema()

    @property
    def protocol(self):
        result = dict(version='native-turn-budget-v1', turn_action_limit=self.turn_action_limit,
                      auxiliary_target_mask=self.auxiliary_target_mask,
                      kerrigan_deployment_mask='adjacent-after-insertion-or-full-board-resolution-v2',
                      jukebox_tier_mask='current-tavern-only-v1',
                      starport_mode_mask='different-once-per-round-before-final-v1',
                      evolution_choice_mask='convertible-or-first-free-v1')
        if self.action_hygiene or self.early_score_weight:
            result.update(version='native-action-rules-v2', action_hygiene=self.action_hygiene,
                          early_score_weight=self.early_score_weight)
        if self.round_score_weights is not None:
            result.update(version='native-action-rules-v3', round_score_weights=list(self.round_score_weights))
        if self.protoss_t6_entry_bonus:
            result.update(version='native-reward-rules-v4', protoss_t6_entry_bonus=self.protoss_t6_entry_bonus,
                          entry_bonus_scope='first actual entry per template per episode; tier=6, race=2')
        if self.tavern_reward_protocol:
            result.update(version='native-reward-rules-v5',
                          early_tavern_bonuses=list(self.early_tavern_bonuses),
                          early_tavern_full_rounds=list(self.early_tavern_full_rounds),
                          early_tavern_fade_rounds=self.early_tavern_fade_rounds,
                          tavern_bonus_schedule='fixed until explicit user cancellation; no training-time decay')
        if self.freeze_purchase_commitment:
            result.update(version='native-purchase-refresh-order-v13', freeze_purchase_commitment=True,
                          commitment_observation='legal refresh mask; shared replay-safe input projection',
                          commitment_scope='buy or reserve any good after locking before refresh; locking, leveling and ending remain legal')
        if self.power_scoring_v7:
            result.update(version='native-power-scoring-v7', power_scoring_v7=True,
                          ordinary_buff_coefficient=.1, triple_buff_coefficient=.2,
                          projection_ratio_coefficient=.5)
        if self.power_auras_v8:
            from .power_scoring import UNIT_AURA_COEFFICIENTS
            result.update(version='native-power-auras-v8', power_auras_v8=True,
                          unit_aura_coefficients=dict(UNIT_AURA_COEFFICIENTS),
                          unit_aura_scope='real battlefield units; each type once; additive to card buffs')
        if self.power_scoring_v7:
            from .power_scoring import TRIPLE_BUFF_UPGRADES
            result.update(version='native-selected-buffs-scoring-v4',
                          conditional_buff_rewards=dict(poison_card_races={'terran':.1,'protoss':.1,'zerg':.15,'neutral':.15},
                              electromagnetic_tempest=.15,nova_airdrop=dict(range_threshold=5.,short=.1,long=-.1,range='maximum battle weapon range including active upgrades')),
                          selected_upgrade_coefficients={10:.15,11:.15,16:.15,17:.125,20:.15,21:.15,31:.15,34:.05,39:.15,40:.15},
                          nano_hormone_nonbiological_multiplier=.5,
                          reflect_poison_synergy=.1, devour_first=.15, devour_additional=.05, potential_sunshine_pair=.25,
                          shield_charge_upgrade_id=19, shield_per_energy=5.,
                          shield_charge_ratio_coefficient=.5, shield_charge_nonstacking=True,
                          void_energy_upgrade_id=37, void_energy_ratio_coefficient=.5,
                          void_energy_nonstacking=True,
                          inner_potential_upgrade_id=27,
                          inner_potential_requires_sunshine_id=28,
                          sunshine_scope='same card; current attached buffs',
                          gold_card_coefficient=0.,
                          triple_buff_upgrade_ids=sorted(TRIPLE_BUFF_UPGRADES),
                          triple_buff_scope='attached triple-reward upgrade definitions; additive per occurrence')
            from ..native.scoring import (ADDON_SYNERGY_COEFFICIENT, ADDON_SYNERGY_MAX_STACKS,
                                          ADDON_SYNERGY_UPGRADE)
            from ..native.range_buffs import PER_POINT, SHRINK_SIZE, DEFAULTS as RANGE_DEFAULTS
            result.update(
                addon_synergy_upgrade_id=ADDON_SYNERGY_UPGRADE,
                addon_synergy_coefficient=ADDON_SYNERGY_COEFFICIENT,
                addon_synergy_max_stacks=ADDON_SYNERGY_MAX_STACKS,
                addon_synergy_scope='matching Reactor or TechLab; TechReactor matches both, one stack per upgraded source card',
                range_power_per_point=PER_POINT,
                range_compound_defaults=dict(RANGE_DEFAULTS),
                shrink_beam_upgrade_id=36,
                shrink_beam_ranged_coefficient=RANGE_DEFAULTS[36],
                shrink_beam_melee_coefficient=SHRINK_SIZE,
                shrink_beam_scope='size on real units with durability; range on ranged weapons; dynamic Kerrigan health')
        result['observation_encoding'] = self.observation_encoding
        result.update(version='native-heroes16-golden-v1', golden_upgrade_id=6, golden_per_card=.1,
                      golden_scope='live gold cards except identity 8; includes eggs and miners')
        result.update(version='native-kerrigan-half-tavern-v1', kerrigan_health_threshold=5000, kerrigan_low=1., kerrigan_high=.5, queen_low=1.5, queen_high=1., queen_fixed_power=25000)
        from ..native.hero24_rewards import protocol
        result['hero_reward_protocol'] = protocol()
        result.update(version='native-reward-rules-v8', battery_power_bonus=.20, ordinary_viking_power=150, ordinary_viking_observation_power=200, unit_reward_balance='unit-reward-only-v6', crowd_diminishing='ground-crowd-smooth60-v2',
                      drill_points_cap=12, drill_observation_cap_before_log=True,
                      drill_overflow_refund=False)
        result['buff_concentration'] = dict(version=CONCENTRATION_PROTOCOL, bonuses=list(BONUSES),
            excluded_upgrade_ids=sorted(EXCLUDED), scope='effective attached combat layers per card; once after existing scoring')
        from ..native.poison import PROTOCOL as POISON_PROTOCOL
        result['poison'] = dict(version=POISON_PROTOCOL, upgrade_id=31,
            formula='base coefficient * actual additive damage multiplier; never attack speed',
            base_by_card_race=dict(terran=.1,protoss=.1,zerg=.15,neutral=.15),
            sources='attached damage upgrades, golden cards, promotion, void energy and effective-ground Forge',
            stacking='once; reflect synergy remains separate')
        from ..native.void_crystal import PROTOCOL as CRYSTAL_PROTOCOL, COEFFICIENTS, DEFAULT
        result['void_crystal'] = dict(version=CRYSTAL_PROTOCOL,upgrade_id=18,default=DEFAULT,
            unit_coefficients=dict(COEFFICIENTS),weighting='real unit reward values; additive once',
            concentration='zero-coefficient units do not enable this upgrade')
        from ..native.sunshine import PROTOCOL, POINTS
        result['sunshine'] = dict(version=PROTOCOL, points=[list(p) for p in POINTS],
            vitals='per-unit max life + shields after attached bonuses, promotion, projection, forge, sacrifice and roach; fixed shields use existing coverage',
            interpolation='piecewise linear, clamped to [0, .3]', pair_coefficient=.25 if self.power_scoring_v7 else .2,
            pairing='consume potential/sunshine pairs before independent recovery; Tank has no potential drain',
            weighting='unit reward value, including dynamic Kerrigan value; never total card health',
            concentration='paired layers remain effective; independent zero-benefit layers excluded')
        result['unit_reward_values'] = {kind:self.rules.reward_unit_values[kind] for kind in (
            'Queen','Infestor','Viper','DuskWing','Battlecruiser','Battlecruiser2')}
        from ..native.shield_melee import GROUND_DISCOUNT_ADDITIONAL, GROUND_ONLY_EXEMPT
        result["shield_melee"] = dict(shield=".5*V*log1p(extra/H)", ground_only=.3,
            ground_only_excluded_units=sorted(GROUND_ONLY_EXEMPT),
            ground_discount_additional_units=sorted(GROUND_DISCOUNT_ADDITIONAL),
            ground_only_scope='ground weapons without air weapons plus the listed low anti-air units; all Liberator forms, all Viking forms, Queen and Infestor excluded',
            gravity_relief=1., gravity_full_support_fraction=.3, gravity_ordinary_buff=.05, reflect_gravity_full_relief=True, composition="race-neutral-base")
        if self.freeze_end_turn:
            result['freeze_end_turn'] = 'explicit-end-only-v1'
        return result

    @property
    def _configuration(self):
        result = super()._configuration + (self.protocol['version'], self.turn_action_limit, self.auxiliary_target_mask)
        if self.action_hygiene or self.early_score_weight or self.round_score_weights is not None:
            result += (self.action_hygiene, self.early_score_weight)
        if self.round_score_weights is not None:
            result += (self.round_score_weights,)
        if self.protoss_t6_entry_bonus:
            result += (self.protoss_t6_entry_bonus,)
        if self.tavern_reward_protocol:
            result += (self.early_tavern_bonuses,
                       self.early_tavern_full_rounds, self.early_tavern_fade_rounds)
        if self.freeze_purchase_commitment:
            result += (True,)
        if self.power_scoring_v7:
            result += ('power-scoring-v7',)
        if self.power_auras_v8:
            result += ('power-auras-v8',)
        result += (self._training_schema['hash'],)
        if self.freeze_end_turn:
            result += ('freeze-end-only-v1',)
        return result

    def base_power(self):
        from ..native.combat_power import raw_power
        return raw_power(self)

    def _record_round_score(self):
        super()._record_round_score()
        if self.power_scoring_v7:
            self.round_base_scores[self.state.round] = self.base_power()
        r = self.state.round
        if self.power_floor_enabled and 1 <= r <= TRAINING_ROUNDS and self.round_power_floor_thresholds[r-1] > 0 and r not in self.round_power_floor_records:
            threshold = self.round_power_floor_thresholds[r-1]
            public = self.power(unit_values=getattr(self, 'public_unit_values', self.power_unit_values))
            weight = self.round_score_weights[r-1] if self.round_score_weights is not None else (self.early_score_weight / 6 if r < 7 else self.late_score_weights[r-7])
            penalty = self.power_floor_penalty_coefficient * max(0., threshold-public) * weight
            self.round_power_floor_records[r] = (float(public), float(penalty))

    def observe(self):
        observation = super().observe()
        if self.freeze_purchase_commitment:
            from .freeze_commitment import observe
            observation = observe(self, observation)
        return observation

    def _commitment_due(self):
        return bool(self.freeze_purchase_commitment and self.committed_shop_ids
                    and not self.state.player['gv_陈列商品被锁定'])

    def _sync_commitment(self):
        if self.committed_shop_ids:
            self.committed_shop_ids.intersection_update(self.state.shop_ids[1:9])
            if not self.committed_shop_ids:
                # Only automatic game effects can remove all retained goods;
                # refreshing and buying unrelated replacement goods are masked.
                self.commitments_unavailable += 1

    def potential(self):
        if self.round_score_weights is not None:
            if self.state.done:
                return 0.
            remaining = sum(w for r, w in enumerate(self.round_score_weights, 1) if r not in self.state.round_scores)
            return remaining * self.power() / self.scale
        base = super().potential()
        if self.state.done:
            return base
        remaining = sum(r not in self.state.round_scores for r in range(1, 7))
        return base + self.early_score_weight * remaining / 6 * self.power() / self.scale

    def objective(self):
        return self.power_objective() + (self.entry_bonus_total() + self.tavern_bonus) * self.scale - self.power_floor_penalty_total()

    def power_floor_penalty_total(self):
        return sum(penalty for _, penalty in self.round_power_floor_records.values())

    def tavern_entry_reward(self, tier, round_number):
        """Only current round and destination tier matter; tiers never decrease."""
        if tier not in (4, 5, 6):
            return 0.
        fraction = max(0., min(1., 1. - (round_number - self.early_tavern_full_rounds[tier - 4])
                               / self.early_tavern_fade_rounds))
        return self.early_tavern_bonuses[tier - 4] * fraction

    def power_objective(self):
        if self.round_score_weights is not None:
            return sum(w * self.state.round_scores.get(r, 0.) for r, w in enumerate(self.round_score_weights, 1))
        return super().objective() + self.early_score_weight * sum(
            self.state.round_scores.get(r, 0.) for r in range(1, 7)) / 6

    def entry_bonus_total(self):
        return self.protoss_t6_entry_bonus * len(self.rewarded_entry_templates)

    def _enter_card(self, template_id, slot):
        # Reward the real entry operation, including reserve deployment and
        # discoveries. Buying into reserve, swaps and copied effects do not count.
        super()._enter_card(template_id, slot)
        template = self.rules.templates[template_id]
        if self.protoss_t6_entry_bonus and template.tier == 6 and template.race == 2:
            self.rewarded_entry_templates.add(template_id)

    def _step(self, action, *, compute_reward=True, score_cache=None):
        if not compute_reward:
            return super()._step(action, compute_reward=False, score_cache=score_cache)
        previous = set(self.state.round_scores)
        bonus_before = self.entry_bonus_total()
        tavern_before = self.tavern_bonus
        floor_before = self.power_floor_penalty_total()
        obs, reward, done, truncated, info = super()._step(
            action, compute_reward=compute_reward, score_cache=score_cache)
        reward += self.entry_bonus_total() - bonus_before
        reward += self.tavern_bonus - tavern_before
        reward -= (self.power_floor_penalty_total() - floor_before) / self.scale
        if self.round_score_weights is not None:
            reward += sum((self.round_score_weights[r-1] - (self.late_score_weights[r-7] if r >= 7 else 0.)) * value / self.scale
                          for r, value in self.state.round_scores.items() if r not in previous)
            return obs, float(reward), done, truncated, info
        early = sum(value for r, value in self.state.round_scores.items() if r <= 6 and r not in previous)
        reward += self.early_score_weight * early / (6 * self.scale)
        return obs, float(reward), done, truncated, info

    def reset(self, seed=0, options=None):
        self.round_base_scores = {}
        self.round_power_floor_records = {}
        self.turn_steps = self.forced_turns = 0
        self.last_forced = False
        self.rewarded_entry_templates = set()
        self.tavern_bonus = 0.
        self.round_tavern_levels = {}
        self.committed_shop_ids = set()
        self.commitments_created = self.commitments_fulfilled = self.commitments_unavailable = 0
        return super().reset(seed, options)

    def _pending(self):
        return bool(self.state.hero_state.get('stage') or self.state.selection or self.state.target or self.state.choices)

    def legal_actions(self):
        result = super().legal_actions()
        state = self.state
        if state.done:
            return result
        if self._pending():
            if state.choices and not (state.hero_state.get('stage') or state.selection or state.target):
                choice = state.choices[0]
                if choice.purpose == 'hero_oracle' and choice.footer == 'hero_cancel':
                    return [action for action in result if action != Action('choice_button')]
            return result
        # Imported historical episodes may already exceed the new budget.
        # Expose end_turn to the policy, rather than silently replacing its
        # sampled action or discarding its transition/reward.
        if self.turn_action_limit and self.turn_steps >= self.turn_action_limit:
            return [Action('end_turn')]
        if self.auxiliary_target_mask and not any(self.state.board):
            result = [action for action in result if not (
                action.kind in ('buy', 'play') and self.rules.templates[
                    self.state.shop[action.index + (8 if action.kind == 'play' else 0)]].identity == 3)]
        # Pending choices above always resolve before this ordinary-action mask.
        # Keep an explicit end_turn transition so reward is attributed to ending.
        if self.freeze_end_turn:
            if self.state.player['gv_陈列商品被锁定']:
                return [Action('end_turn')]
            if self.state.round == TRAINING_ROUNDS or not any(self.state.shop[1:9]):
                result = [a for a in result if a.kind != 'freeze']
        if self.action_hygiene:
            from .action_rules import constrain
            result = constrain(self, result)
        if self.freeze_purchase_commitment:
            from .freeze_commitment import constrain
            result = constrain(self, result)
        return result

    def _apply(self, action):
        old_round = self.state.round
        was_pending = self._pending()
        old_tier = self.state.player['gv_玩家的酒馆等级']
        overdue = bool(self.turn_action_limit and self.turn_steps >= self.turn_action_limit)
        self.last_forced = False
        retained_purchase = self._commitment_due() and action.kind in ('buy', 'reserve')
        purchased_id = self.state.shop_ids[action.index] if retained_purchase else None
        super()._apply(action)
        if self.freeze_purchase_commitment:
            if retained_purchase and self.state.shop_ids[action.index] != purchased_id:
                self.committed_shop_ids.clear()
                self.commitments_fulfilled += 1
            elif action.kind == 'freeze':
                if not self.committed_shop_ids:
                    self.committed_shop_ids = {i for i in self.state.shop_ids[1:9] if i}
                    self.commitments_created += 1
            self._sync_commitment()
        new_tier = self.state.player['gv_玩家的酒馆等级']
        if action.kind == 'upgrade_tavern' and new_tier == old_tier + 1:
            self.tavern_bonus += self.tavern_entry_reward(new_tier, old_round)
        if self.state.done or self.state.round != old_round:
            self.round_tavern_levels[old_round] = new_tier
            self.turn_steps = 0
            if overdue and action.kind == 'end_turn':
                self.forced_turns += 1
                self.last_forced = True
            return
        self.turn_steps += int(not was_pending)
        if (self.turn_action_limit and self.turn_steps >= self.turn_action_limit
                and not self._pending()):
            # This runs inside NativeEconomy._step's ONE transaction. Its
            # reward includes all end/start events; steps/trace record only
            # the real policy decision. Pending choices are never skipped.
            super()._apply(Action('end_turn'))
            if self.freeze_purchase_commitment:
                self._sync_commitment()
            self.round_tavern_levels[old_round] = self.state.player['gv_玩家的酒馆等级']
            self.turn_steps = 0
            self.forced_turns += 1
            self.last_forced = True

    def get_state(self):
        snapshot = TrainingSnapshot(super().get_state(), self.turn_steps, self.forced_turns, self.last_forced)
        if self.protoss_t6_entry_bonus:
            snapshot = EntryRewardSnapshot(snapshot, tuple(sorted(self.rewarded_entry_templates)))
        if self.tavern_reward_protocol:
            snapshot = TavernRewardSnapshot(snapshot, self.tavern_bonus, tuple(sorted(self.round_tavern_levels.items())))
        if self.freeze_purchase_commitment:
            snapshot = FreezeCommitmentSnapshot(snapshot, tuple(sorted(self.committed_shop_ids)),
                self.commitments_created, self.commitments_fulfilled, self.commitments_unavailable)
        if self.power_scoring_v7:
            snapshot = PowerScoringSnapshot(snapshot, tuple(sorted(self.round_base_scores.items())))
        if self.power_floor_enabled or self.round_power_floor_records:
            snapshot = PowerFloorSnapshot(snapshot, tuple((r,*values) for r,values in sorted(self.round_power_floor_records.items())))
        return snapshot

    def set_state(self, snapshot):
        floor_records = {}
        if isinstance(snapshot, PowerFloorSnapshot):
            if (snapshot.format_version != 1 or not isinstance(snapshot.records, tuple)
                    or any(not isinstance(row,tuple) or len(row)!=3 or type(row[0]) is not int or not 1<=row[0]<=TRAINING_ROUNDS
                           or any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in row[1:]) for row in snapshot.records)
                    or tuple(sorted(set(row[0] for row in snapshot.records)))!=tuple(row[0] for row in snapshot.records)):
                raise ValueError('Invalid power floor snapshot')
            floor_records = {r:(power,penalty) for r,power,penalty in snapshot.records}
            snapshot = snapshot.training
        base_scores = {}
        if self.power_scoring_v7:
            if (not isinstance(snapshot, PowerScoringSnapshot) or snapshot.format_version != 1
                    or not isinstance(snapshot.round_base_scores, tuple)
                    or any(type(r) is not int or not 1 <= r <= TRAINING_ROUNDS or not isinstance(p, (int, float))
                           or not math.isfinite(p) or p < 0 for r, p in snapshot.round_base_scores)
                    or tuple(sorted(dict(snapshot.round_base_scores).items())) != snapshot.round_base_scores):
                raise ValueError('Invalid base power snapshot')
            base_scores = dict(snapshot.round_base_scores)
            snapshot = snapshot.training
        commitment = None
        if self.freeze_purchase_commitment:
            if (not isinstance(snapshot, FreezeCommitmentSnapshot) or snapshot.format_version != 1
                    or not isinstance(snapshot.shop_ids, tuple)
                    or any(type(i) is not int or i <= 0 for i in snapshot.shop_ids)
                    or tuple(sorted(set(snapshot.shop_ids))) != snapshot.shop_ids
                    or any(type(n) is not int or n < 0 for n in (snapshot.created, snapshot.fulfilled, snapshot.unavailable))
                    or snapshot.created != snapshot.fulfilled + snapshot.unavailable + bool(snapshot.shop_ids)):
                raise ValueError('Invalid freeze commitment snapshot')
            commitment = snapshot
            snapshot = snapshot.training
        tavern_bonus, levels = 0., {}
        if self.tavern_reward_protocol:
            if (not isinstance(snapshot, TavernRewardSnapshot) or snapshot.format_version != 1
                    or not isinstance(snapshot.tavern_bonus, (float, int))
                    or not math.isfinite(snapshot.tavern_bonus)
                    or not 0 <= snapshot.tavern_bonus <= sum(self.early_tavern_bonuses) + 1e-12
                    or not isinstance(snapshot.round_tavern_levels, tuple)
                    or any(type(r) is not int or not 1 <= r <= TRAINING_ROUNDS or type(t) is not int or not 1 <= t <= 6
                           for r, t in snapshot.round_tavern_levels)
                    or tuple(sorted(dict(snapshot.round_tavern_levels).items())) != snapshot.round_tavern_levels):
                raise ValueError('Invalid tavern reward snapshot')
            tavern_bonus, levels = float(snapshot.tavern_bonus), dict(snapshot.round_tavern_levels)
            snapshot = snapshot.training
        rewarded = set()
        if self.protoss_t6_entry_bonus:
            if (not isinstance(snapshot, EntryRewardSnapshot) or snapshot.format_version != 1
                    or not isinstance(snapshot.rewarded_templates, tuple)
                    or any(type(t) is not int or t not in self.rules.templates
                           or self.rules.templates[t].tier != 6 or self.rules.templates[t].race != 2
                           for t in snapshot.rewarded_templates)
                    or tuple(sorted(set(snapshot.rewarded_templates))) != snapshot.rewarded_templates):
                raise ValueError('Invalid entry reward snapshot')
            rewarded = set(snapshot.rewarded_templates)
            snapshot = snapshot.training
        if (not isinstance(snapshot, TrainingSnapshot) or snapshot.format_version != 1
                or not isinstance(snapshot.native, Snapshot)
                or type(snapshot.turn_steps) is not int or not 0 <= snapshot.turn_steps <= snapshot.native.state.steps
                or type(snapshot.forced_turns) is not int or not 0 <= snapshot.forced_turns <= TRAINING_ROUNDS
                or type(snapshot.last_forced) is not bool):
            raise ValueError('Invalid native training snapshot')
        if commitment and (not set(commitment.shop_ids) <= set(snapshot.native.state.shop_ids[1:9])
                           or snapshot.native.state.done and commitment.shop_ids):
            raise ValueError('Invalid retained shop IDs')
        if self.power_scoring_v7 and set(base_scores) != set(snapshot.native.state.round_scores):
            raise ValueError('Base power rounds differ from scored rounds')
        scored_floor_rounds = {r for r in snapshot.native.state.round_scores if self.round_power_floor_thresholds[r-1] > 0}
        if self.power_floor_enabled and set(floor_records) != scored_floor_rounds:
            raise ValueError('Power floor records differ from scored rounds')
        if set(floor_records)-scored_floor_rounds:
            raise ValueError('Power floor records include unscored rounds')
        for r,(public,penalty) in floor_records.items():
            weight = self.round_score_weights[r-1] if self.round_score_weights is not None else (self.early_score_weight / 6 if r < 7 else self.late_score_weights[r-7])
            expected = self.power_floor_penalty_coefficient * max(0.,self.round_power_floor_thresholds[r-1]-public) * weight
            if not math.isclose(penalty,expected,rel_tol=1e-12,abs_tol=1e-9):
                raise ValueError('Power floor penalty disagrees with episode rules')
        super().set_state(snapshot.native)
        self.round_base_scores = base_scores
        self.round_power_floor_records = floor_records
        self.turn_steps, self.forced_turns, self.last_forced = snapshot.turn_steps, snapshot.forced_turns, snapshot.last_forced
        self.rewarded_entry_templates = rewarded
        self.tavern_bonus, self.round_tavern_levels = tavern_bonus, levels
        self.committed_shop_ids = set(commitment.shop_ids) if commitment else set()
        self.commitments_created = commitment.created if commitment else 0
        self.commitments_fulfilled = commitment.fulfilled if commitment else 0
        self.commitments_unavailable = commitment.unavailable if commitment else 0

    def _restore_state_unchecked(self, snapshot):
        """Unwrap our own snapshots without repeating external-input checks."""
        floor_records = {}
        if isinstance(snapshot, PowerFloorSnapshot):
            floor_records = {r: (power, penalty) for r, power, penalty in snapshot.records}
            snapshot = snapshot.training
        base_scores = {}
        if self.power_scoring_v7:
            base_scores = dict(snapshot.round_base_scores)
            snapshot = snapshot.training
        commitment = None
        if self.freeze_purchase_commitment:
            commitment, snapshot = snapshot, snapshot.training
        tavern_bonus, levels = 0., {}
        if self.tavern_reward_protocol:
            tavern_bonus, levels = float(snapshot.tavern_bonus), dict(snapshot.round_tavern_levels)
            snapshot = snapshot.training
        rewarded = set()
        if self.protoss_t6_entry_bonus:
            rewarded = set(snapshot.rewarded_templates)
            snapshot = snapshot.training
        NativeEconomy._restore_state_unchecked(self, snapshot.native)
        self.round_base_scores = base_scores
        self.round_power_floor_records = floor_records
        self.turn_steps, self.forced_turns, self.last_forced = snapshot.turn_steps, snapshot.forced_turns, snapshot.last_forced
        self.rewarded_entry_templates = rewarded
        self.tavern_bonus, self.round_tavern_levels = tavern_bonus, levels
        self.committed_shop_ids = set(commitment.shop_ids) if commitment else set()
        self.commitments_created = commitment.created if commitment else 0
        self.commitments_fulfilled = commitment.fulfilled if commitment else 0
        self.commitments_unavailable = commitment.unavailable if commitment else 0

    def replay_state(self):
        from .native_snapshot import encode
        return dict(seed=self.seed, actions=list(self.state.trace), schema=self.schema['hash'],
                    backend='handwritten-python', rules_fingerprint=self.rules.fingerprint,
                    protocol=self.protocol, replay_format_version=1, snapshot=encode(self.get_state()))

    def restore_replay(self, replay):
        from .native_snapshot import decode
        # Protocol is descriptive reward/mask metadata, not a snapshot format.
        # State compatibility is checked by schema, rules and set_state below.
        if (replay.get('backend') != 'handwritten-python' or replay.get('rules_fingerprint') != self.rules.fingerprint
                or replay.get('schema') != self._training_schema['hash']
                or replay.get('replay_format_version') != 1):
            raise ValueError('Replay backend/rules/schema/format mismatch')
        snapshot = decode(replay['snapshot'])
        training = snapshot.training if isinstance(snapshot, PowerFloorSnapshot) else snapshot
        training = training.training if isinstance(training, PowerScoringSnapshot) else training
        training = training.training if isinstance(training, FreezeCommitmentSnapshot) else training
        training = training.training if isinstance(training, TavernRewardSnapshot) else training
        training = training.training if isinstance(training, EntryRewardSnapshot) else training
        if not isinstance(training, TrainingSnapshot) or training.native.state.seed != replay['seed'] or training.native.state.trace != replay['actions']:
            raise ValueError('Replay snapshot/history mismatch')
        self.set_state(snapshot)
        return self.observe()

    @property
    def schema(self):
        return self._training_schema if self.state is not None else None

    @property
    def seed(self):
        return self.state.seed

    @property
    def steps(self):
        return self.state.steps

    @property
    def round_scores(self):
        return self.state.round_scores

    def info(self):
        result = super().info()
        result['migration_complete'] = True
        if self.power_scoring_v7:
            result.update(base_power=self.base_power(), base_rounds=dict(self.round_base_scores),
                          base_late_objective=sum(w * self.round_base_scores.get(r, 0.) for r, w in enumerate(self.late_score_weights, 7)),
                          base_early_power_mean=sum(self.round_base_scores.get(r, 0.) for r in range(1, 7)) / 6)
        result.update(training_protocol=self.protocol, turn_actions=self.turn_steps,
                      forced_end_turn=self.last_forced, forced_end_turns=self.forced_turns)
        result.update(late_objective=super().objective(), early_power_mean=sum(
            self.state.round_scores.get(r, 0.) for r in range(1, 7)) / 6,
            early_score_weight=self.early_score_weight)
        result.update(power_objective=self.power_objective(), entry_bonus=self.entry_bonus_total(),
                      protoss_t6_entries=len(self.rewarded_entry_templates),
                      rewarded_entry_templates=sorted(self.rewarded_entry_templates))
        result.update(tavern_bonus=self.tavern_bonus, round_tavern_levels=dict(self.round_tavern_levels))
        if self.power_floor_enabled or self.round_power_floor_records:
            result.update(power_floor_penalty=self.power_floor_penalty_total(),
                          round_power_floor_records={r:dict(public_power=p,threshold=self.round_power_floor_thresholds[r-1],
                              weighted_penalty=penalty) for r,(p,penalty) in self.round_power_floor_records.items()})
        if self.freeze_purchase_commitment:
            result.update(freeze_commitments_created=self.commitments_created,
                          freeze_commitments_fulfilled=self.commitments_fulfilled,
                          freeze_commitments_unavailable=self.commitments_unavailable,
                          freeze_commitment_pending=bool(self.committed_shop_ids),
                          committed_shop_slots=[i for i in range(1, 9) if self.state.shop_ids[i] in self.committed_shop_ids])
        return result
