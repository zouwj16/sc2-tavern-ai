"""Net combat objective and durable small summaries for evaluation charts."""
import hashlib
import json


def preserve_active(data, stop):
    """Keep net summaries before producers discard detailed episodes."""
    while not stop.wait(30):
        for row in data.history.runs():
            if row.get('active'):
                history=data.owner(row['name']).history if hasattr(data,'owner') else data.history
                with history.lock:history._evaluations(row['name'],packed=True)


def penalty(rounds, weights, floors, coefficient):
    return coefficient * sum(weights[r-1] * max(0., floor-rounds.get(r, rounds.get(str(r))))
                             for r, floor in enumerate(floors,1) if floor > 0)


def chart_summary(row, profile, cache):
    if 'net_objective_statistics' in row:return row
    weights=profile.get('round_score_weights')
    if weights is None:return row
    params=(profile.get('live_rules_effective') or {}).get('reward_parameters',{})
    floors=[params.get('round%d_power_floor'%r,0) for r in range(1,len(weights)+1)]
    coefficient=params.get('power_floor_penalty_coefficient',10.)
    identity=json.dumps([row.get('suite_id'),row.get('update'),row.get('statistics'),weights,floors,coefficient],sort_keys=True)
    path=cache/(hashlib.sha256(identity.encode()).hexdigest()+'.json')
    if path.exists():return dict(row,**json.loads(path.read_text('utf8')))
    episodes=row.get('episodes')
    if not episodes:return row
    from .evaluation import statistics
    penalties=[penalty(e['rounds'],weights,floors,coefficient) for e in episodes]
    summary=dict(net_objective_statistics=statistics([e['objective']-p for e,p in zip(episodes,penalties)]),
                 power_floor_penalty_statistics=statistics(penalties))
    from .monitoring import atomic_json
    cache.mkdir(parents=True,exist_ok=True);atomic_json(path,summary)
    return dict(row,**summary)
