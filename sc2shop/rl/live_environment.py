"""Episode-boundary rule swaps; inherited per-action execution is unchanged."""
from sc2shop.rounds import TRAINING_ROUNDS, score_weights
from collections import OrderedDict
from dataclasses import dataclass
from types import MappingProxyType

from .native_environment import NativeTrainingEnv
from ..native.live_rules import empty_plan,effective,normalize,validate_effective
from ..native.reward_defaults import POWER_FLOOR_PENALTY_COEFFICIENT


@dataclass(frozen=True)
class LiveRuleSnapshot:
    native: object
    active: dict
    pending: dict


_CACHE=OrderedDict()


class LiveTrainingEnv(NativeTrainingEnv):
    def __init__(self,live_rules_effective=None,**options):
        super().__init__(**options)
        self._live_base_values=self.power_unit_values;self._live_base_pool=dict(self.pool_copies)
        self._live_base_weights=self.round_score_weights
        self._live_empty=effective(normalize(empty_plan(),self.rules),0,self.rules)[0]
        self._live_active=self._live_pending=self._compile(live_rules_effective or self._live_empty)
        self._activate(self._live_active)

    def _compile(self,document):
        key=(self.rules.fingerprint,self.race_power_coefficients,tuple(sorted(self._live_base_pool.items())),self._live_base_weights,document['revision'])
        if isinstance(document,MappingProxyType) and key in _CACHE:return _CACHE[key]
        if isinstance(document,MappingProxyType):
            def plain(value):
                if isinstance(value,MappingProxyType):return {k:plain(v) for k,v in value.items()}
                if isinstance(value,tuple):return [plain(v) for v in value]
                return value
            document=plain(document)
        document=validate_effective(document,self.rules)
        if key in _CACHE:
            _CACHE.move_to_end(key);return _CACHE[key]
        from ..native.race_power import RACES,unit_races
        values=dict(self._live_base_values) if document['reward_values'] else self._live_base_values
        factors=dict(zip(RACES,self.race_power_coefficients));races=unit_races()
        for unit,value in document['reward_values'].items():values[unit]=value*factors[races[unit]]
        public=dict(self.rules.reward_unit_values) if document['permanent_values'] else self.rules.reward_unit_values
        for unit,value in document['permanent_values'].items():public[unit]=value
        pool=dict(self._live_base_pool);pool.update({int(k):v for k,v in document['pool_copies'].items()})
        if any(pool[index] > 0 for index in set(pool)&set(self.banned_cards)):
            raise ValueError('Live pool rule conflicts with banned cards')
        from ..native.rules import _freeze
        from ..native.buff_rewards import compile_coefficients
        from ..native.live_rules import CARD_RACES
        races=document.get('card_race_multipliers',{});cards=document.get('card_multipliers',{})
        card_factors=(tuple(races.get(name,1.) for name in sorted(CARD_RACES,key=CARD_RACES.get)),
                      MappingProxyType({int(k):v for k,v in cards.items()})) if races or cards else None
        result=(_freeze(document),MappingProxyType(values) if isinstance(values,dict) else values,
            MappingProxyType(public) if isinstance(public,dict) else public,MappingProxyType(pool),
            tuple(score_weights(document['round_score_weights'])) if document['round_score_weights'] is not None else self._live_base_weights,
            MappingProxyType(dict(document.get('reward_parameters',{}))),
            MappingProxyType(dict(document.get('permanent_reward_parameters',{}))),
            compile_coefficients(document.get('buff_coefficients',{}),self.rules),
            compile_coefficients(document.get('permanent_buff_coefficients',{}),self.rules),card_factors)
        _CACHE[key]=result
        while len(_CACHE)>16:_CACHE.popitem(last=False)
        return result

    def _activate(self,compiled):
        self.invalidate_step_scores()
        self._live_active=compiled
        _,self.power_unit_values,self.public_unit_values,self.pool_copies,self.round_score_weights,self.live_reward_parameters,self.live_public_reward_parameters,self.live_buff_coefficients,self.live_public_buff_coefficients,self.card_reward_factors=compiled
        self.round_power_floor_thresholds = tuple(float(self.live_reward_parameters.get('round%d_power_floor'%r,0.)) for r in range(1,TRAINING_ROUNDS+1))
        self.power_floor_penalty_coefficient = float(self.live_reward_parameters.get('power_floor_penalty_coefficient',POWER_FLOOR_PENALTY_COEFFICIENT))
        self.power_floor_enabled = self.power_floor_penalty_coefficient > 0 and any(self.round_power_floor_thresholds)
        from ..native.crowd_diminishing import enabled_kinds
        self.live_crowd_kinds=enabled_kinds(self.live_reward_parameters)
        self.live_public_crowd_kinds=enabled_kinds(self.live_public_reward_parameters)
        self.live_flat_buff_coefficients={k:v for k,v in self.live_buff_coefficients.items() if k not in ('14','18')}
        self.live_public_flat_buff_coefficients={k:v for k,v in self.live_public_buff_coefficients.items() if k not in ('14','18')}
        self._live_protocol=super().protocol
        if any(self.round_power_floor_thresholds):
            self._live_protocol['round_power_floor_penalty'] = dict(
                version='public-round-end-shortfall-v1',rounds=list(range(1,TRAINING_ROUNDS+1)),thresholds=list(self.round_power_floor_thresholds),
                coefficient=self.power_floor_penalty_coefficient,weighting='existing round weight; once at round end',
                scope='training reward only; public power and public objective unchanged')
        self._live_protocol['buff_coefficients']={k:dict(v,units=dict(v.get('units',{})))
                                                for k,v in self.live_rules_active.get('buff_coefficients',{}).items()}
        if '14' in self.live_buff_coefficients:
            from ..native.scoring import ADDON_SYNERGY_MAX_STACKS
            default,units=self.live_buff_coefficients['14']
            self._live_protocol.update(addon_synergy_coefficient=default,
                                       addon_synergy_max_stacks=ADDON_SYNERGY_MAX_STACKS,
                                       addon_synergy_unit_coefficients=dict(units))
        if '18' in self.live_buff_coefficients:
            default,units=self.live_buff_coefficients['18']
            self._live_protocol['void_crystal']=dict(self._live_protocol['void_crystal'],default=default,unit_coefficients=dict(units))
        self._live_protocol['queen_fixed_power']=self.live_reward_parameters.get('kerrigan_queen_bonus',25000)
        for key in ('kerrigan_health_soft_cap','kerrigan_health_excess_coefficient'):
            if key in self.live_reward_parameters:self._live_protocol[key]=self.live_reward_parameters[key]
        if self.live_rules_active['revision']!=self._live_empty['revision']:
            self._live_protocol=dict(self._live_protocol,live_rules_revision=self.live_rules_active['revision'])

    @property
    def live_rules_active(self):return self._live_active[0]

    def stage_live_rules(self,document):
        self._live_pending=self._compile(document)
        return self.live_rules_active['revision']

    def reset(self,seed=0,options=None):
        self._activate(self._live_pending)
        return super().reset(seed,options)

    @property
    def protocol(self):
        return dict(self._live_protocol)

    def get_state(self):
        return LiveRuleSnapshot(super().get_state(),self._live_active[0],self._live_pending[0])

    def set_state(self,snapshot):
        if isinstance(snapshot,LiveRuleSnapshot):
            active,pending=self._compile(snapshot.active),self._compile(snapshot.pending)
            self._activate(active);self._live_pending=pending;snapshot=snapshot.native
        return super().set_state(snapshot)

    def _restore_state_unchecked(self,snapshot):
        if snapshot.active is not self._live_active[0]:
            self._activate(self._compile(snapshot.active))
        if snapshot.pending is not self._live_pending[0]:
            self._live_pending=self._compile(snapshot.pending)
        return NativeTrainingEnv._restore_state_unchecked(self,snapshot.native)

    def restore_replay(self,replay):
        from .native_snapshot import encode,decode
        snapshot=decode(replay['snapshot'])
        if isinstance(snapshot,LiveRuleSnapshot):
            active,pending=self._compile(snapshot.active),self._compile(snapshot.pending)
            self._activate(active);self._live_pending=pending
            replay=dict(replay,snapshot=encode(snapshot.native))
        else:
            self._activate(self._compile(self._live_empty));self._live_pending=self._live_active
        return super().restore_replay(replay)
