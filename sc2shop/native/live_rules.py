"""Validated data-only rule editions; never perform file I/O in environments."""
from sc2shop.rounds import TRAINING_ROUNDS, score_weights
import copy
import hashlib
import json
import math


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def empty_plan():
    return dict(version=1,revision=0,permanent=dict(card_pool_copies={},unit_values={},round_score_weights=None,reward_parameters={}),temporary=[])


# Template race codes; a card keeps its template race when its units change race.
CARD_RACES={'terran':0,'zerg':1,'protoss':2,'neutral':3}


def _number(value,maximum):
    if type(value) not in (int,float) or not math.isfinite(value) or not 0<=value<=maximum:
        raise ValueError('Expected finite nonnegative rule value')
    return value


def _operations(data,rules,temporary=False):
    keys={'card_pool_copies','unit_values','round_score_weights','reward_parameters','buff_coefficients','card_race_multipliers','card_multipliers'}|({'unit_multipliers'} if temporary else set())
    # Keep unused plans byte-for-byte compatible with saved episode editions.
    if not temporary and isinstance(data,dict) and 'hero_probabilities' in data:keys.add('hero_probabilities')
    if not temporary and isinstance(data,dict) and 'banned_card_sales' in data:keys.add('banned_card_sales')
    if not isinstance(data,dict) or set(data)-keys:raise ValueError('Unknown rule operation')
    result={key:{} for key in keys}
    result['round_score_weights']=None
    for key,values in data.items():
        if key=='banned_card_sales':
            if not isinstance(values,list) or any(type(v) is not int or v<=0 or v not in rules.templates for v in values):
                raise ValueError('banned_card_sales must be a list of existing integer template IDs')
            if len(set(values))!=len(values):raise ValueError('Duplicate banned_card_sales ID')
            result[key]=sorted(values)
            continue
        if key=='buff_coefficients':
            from .buff_rewards import normalize as normalize_buffs
            result[key]=normalize_buffs(values,rules)
            continue
        if key=='round_score_weights':
            if values is not None:
                if not isinstance(values,(list,tuple)) or len(values) not in (TRAINING_ROUNDS - 1, TRAINING_ROUNDS):raise ValueError('Expected weights for 15 or 16 rounds')
                for value in values:_number(value,1e6)
                if sum(values)<=0:raise ValueError('Round weights must have a positive total')
                result[key]=score_weights(values)
            continue
        if not isinstance(values,dict):raise ValueError('Operation values must be objects')
        if key=='hero_probabilities':
            from .heroes import NAMES
            if set(values)-set(NAMES):raise ValueError('Unknown hero probability')
            for value in values.values():_number(value,1)
            if sum(values.values())>1:raise ValueError('Hero probabilities exceed one')
        for identity,value in values.items():
            if key=='hero_probabilities':pass
            elif key=='card_pool_copies':
                if not isinstance(identity,str) or not identity.isdecimal() or str(int(identity))!=identity:
                    raise ValueError('Card IDs must be canonical decimal strings')
                card=rules.templates.get(int(identity))
                if not card or card.identity in (2,3,4) or not 1<=card.tier<=6:
                    raise ValueError('Card cannot enter the ordinary pool: '+identity)
                if type(value) is not int or not 0<=value<=1000:raise ValueError('Copies must be 0..1000')
            elif key=='reward_parameters':
                if identity=='hyperion_full_count':
                    if type(value) is not int or not 0<=value<=1000:
                        raise ValueError('Hyperion full-value count must be an integer from 0 to 1000')
                    result[key][identity]=value
                    continue
                if identity in tuple(f'round{r}_power_floor' for r in range(1,TRAINING_ROUNDS+1))+('power_floor_penalty_coefficient',):
                    _number(value,1e9)
                    result[key][identity]=value
                    continue
                if identity.startswith('crowd_enabled_'):
                    from .crowd_diminishing import AVAILABLE_KINDS
                    if identity.removeprefix('crowd_enabled_') not in AVAILABLE_KINDS or value not in (0,1):
                        raise ValueError('Crowd membership needs a supported unit and 0 or 1')
                    result[key][identity]=value
                    continue
                if identity not in ('kerrigan_queen_bonus','kerrigan_health_soft_cap','kerrigan_health_excess_coefficient','nova_airdrop_range_threshold','nova_airdrop_short_coefficient','nova_airdrop_long_coefficient'):raise ValueError('Unknown reward parameter: '+str(identity))
                if identity=='kerrigan_health_excess_coefficient' and not 0<=value<=1:raise ValueError('Health excess coefficient must be 0..1')
                _number((value if value>=0 else -value) if identity=='nova_airdrop_long_coefficient' else value,1e9)
            elif key=='card_race_multipliers':
                if identity not in CARD_RACES:raise ValueError('Unknown card race: '+str(identity))
                _number(value,10)
            elif key=='card_multipliers':
                if not isinstance(identity,str) or not identity.isdecimal() or str(int(identity))!=identity or int(identity) not in rules.templates:
                    raise ValueError('Card multipliers need canonical template IDs: '+str(identity))
                _number(value,10)
            else:
                if identity not in rules.reward_unit_values:raise ValueError('Unknown unit ID: '+str(identity))
                _number(value,10000 if key=='unit_multipliers' else 1e9)
            result[key][identity]=value
    if set(result['unit_values']) & set(result.get('unit_multipliers',{})):
        raise ValueError('One temporary layer cannot both replace and multiply the same unit')
    return result


def normalize(plan,rules):
    if not isinstance(plan,dict) or set(plan)!={'version','revision','permanent','temporary'}:
        raise ValueError('Expected version, revision, permanent and temporary')
    if type(plan['version']) is not int or plan['version']!=1:raise ValueError('Unsupported live-rule version')
    if type(plan['revision']) is not int or plan['revision']<0:raise ValueError('Invalid plan revision')
    permanent=_operations(plan['permanent'],rules);layers=[];names=set()
    if not isinstance(plan['temporary'],list) or len(plan['temporary'])>1000:raise ValueError('Invalid temporary layers')
    for layer in plan['temporary']:
        optional={'card_pool_copies','unit_values','unit_multipliers','card_race_multipliers','card_multipliers','round_score_weights','reward_parameters','buff_coefficients'}
        if not isinstance(layer,dict):raise ValueError('Invalid temporary rule fields')
        has_time=bool({'start_seconds','end_seconds','fade_seconds'} & set(layer))
        has_update=bool({'start_update','end_update','fade_updates'} & set(layer))
        if has_time and has_update:raise ValueError('Temporary layer cannot mix update and time bounds')
        if has_time:
            required={'id','start_seconds','end_seconds'};timing={'fade_seconds'}
        else:
            required={'id','start_update','end_update'};timing={'fade_updates'}
        if not required<=set(layer) or set(layer)-required-timing-optional:
            raise ValueError('Invalid temporary rule fields')
        name=layer['id']
        if not isinstance(name,str) or not name or len(name)>100 or name in names:raise ValueError('Duplicate/invalid temporary ID')
        if has_time:
            start,end,fade=layer['start_seconds'],layer['end_seconds'],layer.get('fade_seconds',0.)
            for value in (start,end,fade):_number(value,1e9)
            start,end,fade=float(start),float(end),float(fade)
            if not 0.<=start<end or not 0.<=fade<=end-start:
                raise ValueError('Invalid temporary time interval')
        else:
            start,end,fade=layer['start_update'],layer['end_update'],layer.get('fade_updates',0)
            if any(type(v) is not int for v in (start,end,fade)) or not 0<=start<end or not 0<=fade<=end-start:
                raise ValueError('Invalid temporary update interval')
        ops=_operations({k:v for k,v in layer.items() if k in optional},rules,True)
        for unit,multiplier in ops['unit_multipliers'].items():
            _number(permanent['unit_values'].get(unit,rules.reward_unit_values[unit])*multiplier,1e9)
        if fade and (ops['card_pool_copies'] or ops['round_score_weights'] is not None or ops['reward_parameters'] or ops['buff_coefficients']):
            raise ValueError('Pool and round-weight layers have a fixed end; fading is for unit values')
        fields={('pool',k) for k in ops['card_pool_copies']}|{('unit',k) for k in ops['unit_values']|ops['unit_multipliers']}
        if ops['round_score_weights'] is not None:fields.add(('round_weights',0))
        fields|={('parameter',k) for k in ops['reward_parameters']}
        fields|={('buff',k) for k in ops['buff_coefficients']}
        fields|={('card_race',k) for k in ops['card_race_multipliers']}|{('card',k) for k in ops['card_multipliers']}
        for previous in layers:
            if not (fields & previous['_fields']):continue
            prev_time='start_seconds' in previous
            if prev_time!=has_time:
                raise ValueError('Temporary layers on the same field must share update or time units')
            prev_start=previous['start_seconds'] if prev_time else previous['start_update']
            prev_end=previous['end_seconds'] if prev_time else previous['end_update']
            if start<prev_end and prev_start<end:
                raise ValueError('Overlapping temporary writes require separate time intervals')
        names.add(name)
        bounds=dict(start_seconds=start,end_seconds=end,fade_seconds=fade) if has_time else dict(start_update=start,end_update=end,fade_updates=fade)
        layers.append(dict(id=name,**bounds,_fields=fields,**ops))
    return dict(version=1,revision=plan['revision'],permanent=permanent,
        temporary=[{k:v for k,v in layer.items() if k!='_fields'} for layer in layers])


def next_change_seconds(plan,training_seconds):
    """Next wall-clock training_seconds boundary for time-scheduled temporary layers."""
    next_time=None
    for layer in plan['temporary']:
        if 'start_seconds' not in layer:continue
        start,end,fade=layer['start_seconds'],layer['end_seconds'],layer['fade_seconds']
        if fade and end-fade<=training_seconds<end:return float(training_seconds)
        boundaries=[b for b in (start,end,end-fade) if b>training_seconds]
        if boundaries:
            candidate=min(boundaries)
            next_time=candidate if next_time is None else min(next_time,candidate)
    return next_time


def effective(plan,update,rules,training_seconds=0.):
    """Resolve once at an update boundary; absolute values precede race weights."""
    pools=dict(plan['permanent']['card_pool_copies']);permanent=dict(plan['permanent']['unit_values']);values=dict(permanent)
    weights=plan['permanent'].get('round_score_weights')
    permanent_parameters=dict(plan['permanent'].get('reward_parameters',{}));parameters=dict(permanent_parameters)
    from .buff_rewards import merge
    permanent_buffs=plan['permanent'].get('buff_coefficients',{});buffs=merge({},permanent_buffs)
    races=dict(plan['permanent'].get('card_race_multipliers',{}));cards=dict(plan['permanent'].get('card_multipliers',{}));active=[];next_change=None
    for layer in plan['temporary']:
        if 'start_seconds' in layer:
            start,end,fade=layer['start_seconds'],layer['end_seconds'],layer['fade_seconds']
            if not start<=training_seconds<end:continue
            alpha=min(1.,(end-training_seconds)/fade) if fade else 1.
        else:
            start,end,fade=layer['start_update'],layer['end_update'],layer['fade_updates']
            boundaries=[b for b in (start,end,end-fade) if b>update]
            if boundaries:next_change=min([next_change] + boundaries) if next_change is not None else min(boundaries)
            if not start<=update<end:continue
            alpha=min(1.,(end-update)/fade) if fade else 1.
            if fade and update>=end-fade:next_change=update+1
        active.append(layer['id']);pools.update(layer['card_pool_copies'])
        parameters.update(layer.get('reward_parameters',{}))
        buffs=merge(buffs,layer.get('buff_coefficients',{}))
        if layer.get('round_score_weights') is not None:weights=layer['round_score_weights']
        for unit,value in layer['unit_values'].items():
            baseline=permanent.get(unit,rules.reward_unit_values[unit]);values[unit]=baseline+(value-baseline)*alpha
        for unit,multiplier in layer['unit_multipliers'].items():
            values[unit]=permanent.get(unit,rules.reward_unit_values[unit])*(1.+(multiplier-1.)*alpha)
        for race,multiplier in layer.get('card_race_multipliers',{}).items():
            baseline=plan['permanent'].get('card_race_multipliers',{}).get(race,1.)
            races[race]=baseline+(multiplier-baseline)*alpha
        for card,multiplier in layer.get('card_multipliers',{}).items():
            baseline=plan['permanent'].get('card_multipliers',{}).get(card,1.)
            cards[card]=baseline+(multiplier-baseline)*alpha
    result=dict(version=1,plan_revision=plan['revision'],plan_sha256=digest(plan),active_temporary=active,
        pool_copies=pools,reward_values=values,permanent_values=permanent,round_score_weights=weights,
        reward_parameters=parameters,permanent_reward_parameters=permanent_parameters,
        buff_coefficients=buffs,permanent_buff_coefficients=permanent_buffs)
    # Absent when unused, so documents without race guidance keep their digest.
    if races:result['card_race_multipliers']=races
    if cards:result['card_multipliers']=cards
    if 'banned_card_sales' in plan['permanent']:result['banned_card_sales']=plan['permanent']['banned_card_sales']
    if plan['permanent'].get('hero_probabilities'):
        result['hero_probabilities']=plan['permanent']['hero_probabilities']
    result['revision']=digest(result)
    return result,next_change


def validate_effective(document,rules):
    keys={'version','plan_revision','plan_sha256','active_temporary','pool_copies','reward_values','permanent_values','round_score_weights','revision'}
    # Old active episode editions keep their exact document and digest on restore.
    optional={'reward_parameters','permanent_reward_parameters','buff_coefficients','permanent_buff_coefficients','card_race_multipliers','card_multipliers','hero_probabilities','banned_card_sales'}
    if not isinstance(document,dict) or not keys<=set(document) or set(document)-keys-optional:raise ValueError('Invalid effective rule snapshot')
    if document['revision']!=digest({k:v for k,v in document.items() if k!='revision'}):raise ValueError('Rule snapshot digest mismatch')
    if type(document['version']) is not int or document['version']!=1 or type(document['plan_revision']) is not int or document['plan_revision']<0:
        raise ValueError('Invalid effective rule revision')
    _operations(dict(card_pool_copies=document['pool_copies'],unit_values=document['reward_values'],round_score_weights=document['round_score_weights']),rules)
    _operations(dict(unit_values=document['permanent_values']),rules)
    if 'hero_probabilities' in document:_operations(dict(hero_probabilities=document['hero_probabilities']),rules)
    if 'banned_card_sales' in document:_operations(dict(banned_card_sales=document['banned_card_sales']),rules)
    for key in ('reward_parameters','permanent_reward_parameters'):_operations(dict(reward_parameters=document.get(key,{})),rules)
    for key in ('buff_coefficients','permanent_buff_coefficients'):_operations(dict(buff_coefficients=document.get(key,{})),rules)
    _operations(dict(card_race_multipliers=document.get('card_race_multipliers',{}),
                     card_multipliers=document.get('card_multipliers',{})),rules,True)
    if not isinstance(document['active_temporary'],(list,tuple)) or any(not isinstance(x,str) for x in document['active_temporary']):
        raise ValueError('Invalid active temporary IDs')
    return copy.deepcopy(document)
