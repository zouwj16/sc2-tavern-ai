"""The shared evaluation collection and publication contract for every learner."""

from sc2shop.rounds import TRAINING_ROUNDS

PUBLICATION_PROTOCOL = 'evaluation-publication-v1'
POWER_METRICS_PROTOCOL = 'raw-with-sacrifice-and-final-neutral-v2'


def final_unit_count(env):
    """Real card-unit entries plus active temporary reinforcements, not supply."""
    count = sum(not unit.phantom for card in env.state.board[1:] if card is not None for unit in card.units)
    if env.state.hero in ('干扰者', '王虫'):
        count += sum(not unit.phantom for unit in env.state.temporary_units)
    return count


def unit_count_statistics(episodes):
    from sc2shop.rl.evaluation import statistics
    values = [e.get('final_unit_count') for e in episodes]
    if not values or any(type(v) is not int or v < 0 for v in values): return {}
    return statistics(values)


def raw_power_with_sacrifice(env):
    """Public resource metric; never used for policy inputs or reward scoring."""
    from sc2shop.native.observation_base_power import card_base_power
    sacrifice = env.state.positions['gv_献祭卡牌额外资源']
    return sum(card_base_power(env.rules, card) + int(sacrifice[slot])
               for slot, card in enumerate(env.state.board) if slot and card is not None)


def card_metrics():
    # Experiment bundles contain this exact shared module beside this file.
    # A frozen game package need not be changed to publish read-only telemetry.
    if not __package__:
        import card_power_shares
    else:
        from sc2shop.rl import card_power_shares
    return card_power_shares


class RoundMeasurements:
    def __init__(self, env, enabled=True, *, rounds=TRAINING_ROUNDS):
        env = getattr(env, 'unwrapped', env)
        self.env = env
        self.rounds = rounds
        self.original_power = env.power if enabled else None
        self.reset()
        if enabled: env.power = self.power

    def reset(self):
        self.base = {}
        self.final = {}
        self.levels = {}
        self.final_cards = None
        self.final_unit_count = None
        self.final_unit_composition = None
        self.race_power = {}
        self.neutral_power = {}
        self.race_parts = None

    def power(self, *, unit_values=None):
        value = self.original_power() if unit_values is None else self.original_power(unit_values=unit_values)
        state = self.env.state
        if state.phase == 'shop_end' and state.round not in state.round_scores and state.round not in self.base:
            self.record_round()
        return value

    def record_round(self):
        """Measure an explicit end-of-round state, including CUDA snapshots."""
        state = self.env.state
        self.base[state.round] = raw_power_with_sacrifice(self.env)
        public_values = getattr(self.env, 'public_unit_values', None)
        if public_values is None:
            public_values = self.env.power_unit_values
        self.final[state.round] = self.original_power(unit_values=public_values)
        self.levels[state.round] = state.player['gv_玩家的酒馆等级']
        if state.round == self.rounds:
            self.final_cards = card_metrics().measure(self.env,self.original_power)
            self.final_unit_count = final_unit_count(self.env)
            from .unit_composition import measure
            self.final_unit_composition = measure(self.env)
        from .reward_channels import PowerParts
        if self.race_parts is None: self.race_parts = PowerParts(self.env)
        # Race breakdown is reporting only. Production scoring is not
        # additive over unit values (sacrifice ratios), so a board may
        # have no exact decomposition; record None instead of failing.
        try:
            measured = self.race_parts.measure(self.env)
            self.race_power[state.round] = measured['power']
            self.neutral_power[state.round] = measured['neutral_power']
        except ValueError:
            self.race_power[state.round] = None
            self.neutral_power[state.round] = None

    def episode(self):
        if self.original_power is None: return {}
        if set(self.base) != set(range(1,self.rounds+1)):
            raise ValueError('Evaluation did not measure all expected round ends')
        PROTOCOL = POWER_METRICS_PROTOCOL
        weights = getattr(self.env, 'round_score_weights', None)
        if weights is None:
            weights = [getattr(self.env, 'early_score_weight', 0.) / 6] * 6 + list(self.env.late_score_weights)
        weights = weights[:self.rounds]
        late_weights = self.env.late_score_weights[:max(0, self.rounds - 6)]
        early_rounds = min(6, self.rounds)
        from .reward_channels import shares
        import numpy as np
        decomposed = all(self.race_power[r] is not None for r in range(1,self.rounds+1))
        integrated = (sum((w*np.asarray(self.race_power[r]) for r,w in enumerate(weights,1)), np.zeros(3))
                      if decomposed else None)
        integrated_neutral = (sum(w*np.asarray(self.neutral_power[r]) for r,w in enumerate(weights,1))
                              if decomposed and all(self.neutral_power[r] is not None for r in range(1,self.rounds+1)) else None)
        allocation = shares(integrated) if decomposed else None
        unit_allocation = (shares([*integrated, max(0., float(integrated_neutral))])
                           if integrated is not None and integrated_neutral is not None else None)
        card_allocation = None
        if self.final_cards and isinstance(self.final_cards.get('race_shares'), list):
            candidate = self.final_cards['race_shares']
            if (len(candidate) == 4 and np.isfinite(candidate).all()
                    and (np.asarray(candidate) >= 0).all() and abs(sum(candidate) - 1) < 1e-6):
                card_allocation = [float(v) for v in candidate]
        from .net_objective import penalty
        floor_penalty=penalty(self.final,weights,self.env.round_power_floor_thresholds[:len(weights)],
                              self.env.power_floor_penalty_coefficient) if getattr(self.env,'power_floor_enabled',False) else 0.
        return dict(net_objective=sum(w*self.final[r] for r,w in enumerate(weights,1))-floor_penalty,
                    power_floor_penalty=floor_penalty,power_metrics_protocol=PROTOCOL, rounds=dict(self.final),
                    integrated_power=None if integrated is None else integrated.tolist(),
                    shares=None if allocation is None else allocation.tolist(),
                    unit_race_shares=None if unit_allocation is None else unit_allocation.tolist(),
                    card_race_shares=card_allocation,
                    round_race_power=dict(self.race_power), race_power_protocol='weighted-round-power-prices-v1',
                    objective=sum(w*self.final[r] for r,w in enumerate(weights,1)),
                    power_objective=sum(w*self.final[r] for r,w in enumerate(weights,1)),
                    late_objective=sum(w*self.final[r] for r,w in enumerate(late_weights,7)),
                    early_power_mean=sum(self.final[r] for r in range(1,early_rounds+1))/early_rounds,
                    base_rounds=dict(self.base), round_tavern_levels=dict(self.levels),
                    base_early_power_mean=sum(self.base[r] for r in range(1,early_rounds+1))/early_rounds,
                    base_late_objective=sum(w*self.base[r] for r,w in enumerate(late_weights,7)),
                    base_early_objective=sum(self.base[r] for r in range(1,early_rounds+1))/early_rounds,
                    round10_tavern_level=self.levels.get(10),final_card_power=self.final_cards,
                    **({'final_unit_count':self.final_unit_count} if self.final_unit_count is not None else {}),
                    **({'final_unit_composition':self.final_unit_composition} if self.final_unit_composition is not None else {}))

    def close(self):
        if self.original_power is not None: self.env.power = self.original_power


def round_power_statistics(episodes):
    from math import fsum, isfinite
    horizon = min((max(map(int, e.get('rounds', {})), default=0) for e in episodes), default=0)
    if not episodes or not all(all(r in e.get('rounds',{}) or str(r) in e.get('rounds',{}) for r in range(1,horizon+1)) for e in episodes):
        return {}
    result = {}
    for r in range(1,horizon+1):
        values = [e['rounds'][r] if r in e['rounds'] else e['rounds'][str(r)] for e in episodes]
        if not all(isfinite(v) for v in values): return {}
        result[str(r)] = dict(mean=fsum(values)/len(values), n=len(values))
    return result


def aggregate(episodes):
    from math import fsum, isfinite
    from sc2shop.rl.evaluation import statistics
    PROTOCOL = POWER_METRICS_PROTOCOL
    protocols = {e.get('power_metrics_protocol', 'legacy') for e in episodes}
    if len(protocols) > 1:
        raise ValueError('Cannot aggregate different combat-power protocols')
    def number(mapping, key):
        return mapping[key] if key in mapping else mapping[str(key)]
    result = {}
    counts = unit_count_statistics(episodes)
    if counts: result['final_unit_count_statistics'] = counts
    from .unit_composition import statistics as composition_statistics
    composition = composition_statistics(episodes)
    if composition: result['unit_composition_statistics'] = composition
    grouped = {}
    grouped_unit = {}
    grouped_card = {}
    for row in episodes:
        hero = row.get('hero')
        allocation = row.get('shares')
        if hero and allocation is not None:
            if (len(allocation) != 3 or not all(isfinite(v) and 0 <= v <= 1 for v in allocation)
                    or abs(fsum(allocation)-1) > 1e-6): raise ValueError('Invalid measured race allocation')
            grouped.setdefault(hero, []).append(allocation)
        for key, target in (('unit_race_shares', grouped_unit), ('card_race_shares', grouped_card)):
            values = row.get(key)
            if hero and values is not None:
                if (len(values) != 4 or not all(isfinite(v) and 0 <= v <= 1 for v in values)
                        or abs(fsum(values)-1) > 1e-6):
                    raise ValueError('Invalid measured four-race allocation')
                target.setdefault(hero, []).append(values)
    if grouped or grouped_unit or grouped_card:
        heroes = set(grouped) | set(grouped_unit) | set(grouped_card)
        result['hero_race_statistics'] = {}
        for hero in heroes:
            rows = grouped.get(hero, [])
            unit_rows = grouped_unit.get(hero, [])
            card_rows = grouped_card.get(hero, [])
            entry = dict(n=len(rows) or len(unit_rows) or len(card_rows))
            if rows:
                entry['shares'] = [fsum(row[i] for row in rows)/len(rows) for i in range(3)]
            if unit_rows:
                entry['unit_shares'] = [fsum(row[i] for row in unit_rows)/len(unit_rows) for i in range(4)]
            if card_rows:
                entry['card_shares'] = [fsum(row[i] for row in card_rows)/len(card_rows) for i in range(4)]
            result['hero_race_statistics'][hero] = entry
    if episodes and all(isinstance(e.get('late_objective'), (int, float)) for e in episodes):
        result['late_statistics'] = statistics([e['late_objective'] for e in episodes])
    if episodes and all(all(r in e.get('rounds',{}) or str(r) in e.get('rounds',{}) for r in range(1,7)) for e in episodes):
        result['early_statistics'] = statistics([sum(number(e['rounds'],r) for r in range(1,7))/6 for e in episodes])
    power_rounds = round_power_statistics(episodes)
    if power_rounds: result['round_power_statistics'] = power_rounds
    if episodes and all('base_rounds' in e for e in episodes):
        result.update(base_late_statistics=statistics([e['base_late_objective'] for e in episodes]),
                      base_early_statistics=statistics([e['base_early_objective'] for e in episodes]),
                      base_rounds={str(r):statistics([number(e['base_rounds'],r) for e in episodes]) for r in map(int, power_rounds)},
                      power_metrics_protocol=episodes[0].get('power_metrics_protocol', 'legacy'),
                      score_definition=('Raw: real board unit values plus accumulated sacrifice resources. Final: all combat effects, race neutral; neither includes tavern rewards.'
                                        if protocols == {PROTOCOL} else
                                        'Raw: real board unit values only. Final: all combat effects, race neutral; neither includes tavern rewards.'
                                        if protocols == {'raw-and-final-neutral-v1'} else
                                        'Historical metrics; not comparable to raw/final combat power.'))
        if all(isinstance(e.get('round10_tavern_level'), (int, float)) for e in episodes):
            result['round10_tavern_statistics'] = statistics([e['round10_tavern_level'] for e in episodes])
    for source,target in (('entry_bonus','entry_bonus_statistics'),('protoss_t6_entries','protoss_t6_entry_statistics'),
                          ('tavern_bonus','tavern_bonus_statistics')):
        if episodes and all(isinstance(e.get(source),(int,float)) for e in episodes):
            result[target]=statistics([e[source] for e in episodes])
    if episodes and all(isinstance(e.get('freeze_commitments'),dict) for e in episodes):
        result['freeze_commitment_totals']={key:sum(e['freeze_commitments'][key] for e in episodes)
            for key in ('created','fulfilled','unavailable')}
        result['freeze_commitment_pending']=sum(bool(e.get('freeze_commitment_pending')) for e in episodes)
    return result


def episode(env, info=None, measurements=None):
    """Keep all measured information; normalize the fields shared by all consumers."""
    info=env.info() if info is None else info
    result=dict(info,seed=env.seed,steps=env.steps,packs=list(env.state.packs))
    result['rounds']=dict(info.get('round_scores',env.state.round_scores))
    if env.state.hero:result['hero']=env.state.hero
    result['freeze_commitments']={key:info.get('freeze_commitments_'+key,0)
        for key in ('created','fulfilled','unavailable')}
    # These optional mechanisms contribute exactly zero when the environment
    # does not implement them; their public fields remain stable across tasks.
    for key in ('entry_bonus','tavern_bonus','protoss_t6_entries'):
        result.setdefault(key,0.)
    result.setdefault('freeze_commitment_pending',False)
    if measurements is not None:result.update(measurements.episode())
    return result


def hero_statistics(evaluation, metric='power'):
    from collections import defaultdict
    from math import fsum,isfinite
    if evaluation.get('status')!='complete' or not evaluation.get('episodes'):return {}
    grouped=defaultdict(list)
    for row in evaluation['episodes']:
        hero=row.get('hero');rounds=row.get('rounds',{})
        terminal=evaluation.get('evaluation_rounds',15)
        value=rounds.get(str(terminal),rounds.get(terminal))
        if metric=='objective':value=row.get('objective')
        if (not isinstance(hero,str) or not hero or isinstance(value,bool)
                or not isinstance(value,(float,int)) or not isfinite(value) or (metric=='power' and value<0)):return {}
        grouped[hero].append(value)
    return {hero:dict(mean=fsum(values)/len(values),n=len(values)) for hero,values in grouped.items()}


def evaluation_result(episodes, *, strict=False, expected_rounds=TRAINING_ROUNDS, **metadata):
    """Build the complete public result once. Callers supply only run metadata."""
    from sc2shop.rl.evaluation import statistics
    if not episodes:raise ValueError('Cannot publish an empty evaluation')
    identities=[(e['seed'],e.get('hero'),tuple(e['packs'])) for e in episodes]
    if len(identities)!=len(set(identities)):raise ValueError('Repeated evaluation cases')
    if strict:
        required={'objective','rounds','base_rounds','round_tavern_levels','late_objective',
            'base_late_objective','base_early_objective','round10_tavern_level','final_card_power',
            'power_metrics_protocol','entry_bonus','tavern_bonus','freeze_commitments'}
        for row in episodes:
            missing=required-row.keys()
            if missing:raise ValueError('Incomplete public episode: '+','.join(sorted(missing)))
            for key in ('rounds','base_rounds','round_tavern_levels'):
                if {int(k) for k in row[key]}!=set(range(1,expected_rounds+1)):
                    raise ValueError('Incomplete public round history: '+key)
            if row['power_metrics_protocol'] not in ('raw-and-final-neutral-v1', POWER_METRICS_PROTOCOL):
                raise ValueError('Unrecognized public combat metrics')
            if row['final_card_power'] is None:raise ValueError('Missing final card attribution')
    result=dict(metadata,status='complete',episodes=episodes,
        statistics=statistics([e['objective'] for e in episodes]),
        rounds={str(r):statistics([e['rounds'].get(r,e['rounds'].get(str(r))) for e in episodes])
                for r in range(1,expected_rounds+1) if all(r in e.get('rounds',{}) or str(r) in e.get('rounds',{}) for e in episodes)},
        completion_rate=1.,failures=0,**aggregate(episodes))
    result['card_power_statistics']=card_metrics().statistics(result)
    if all('net_objective' in e for e in episodes):
        result['net_objective_statistics']=statistics([e['net_objective'] for e in episodes])
        result['power_floor_penalty_statistics']=statistics([e['power_floor_penalty'] for e in episodes])
    result['hero_power_statistics']=hero_statistics(result)
    result['hero_objective_statistics']=hero_statistics(result, 'objective')
    import hashlib
    from pathlib import Path
    result['publication']=dict(protocol=PUBLICATION_PROTOCOL,complete=strict,
                               api_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                               fields=sorted(result.keys()-{'episodes','publication'}),episode_fields=sorted(set().union(*(e.keys() for e in episodes))))
    return result
