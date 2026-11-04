"""Per-hero round-15 power rankings from completed evaluation episodes."""
from collections import defaultdict
from math import fsum, isfinite
from functools import lru_cache
from .card_power_shares import PROTOCOL as CARD_SHARE_PROTOCOL
from .evaluation_metrics import hero_statistics

WEIGHTS = tuple(20 - 19*i/9 for i in range(10))

def unified_evaluations(evaluations):
    """One development point per update; retain historical suite provenance."""
    points={}
    for e in evaluations:
        if e.get('suite') not in ('full','quick') or e.get('status')!='complete':continue
        key=e.get('update',0)
        if key not in points or e.get('suite')=='full':points[key]=e
    return sorted(points.values(),key=lambda e:(e.get('steps',0),e.get('update',0)))

def evaluation_views(evaluations,lineage,heroes, *, metric='power'):
    points=[dict(e,suite='full',original_suite=e.get('suite')) for e in unified_evaluations(evaluations)]
    result={}
    for view,window in (('recent',points[-1:]),('rolling',points[-10:])):
        result[view]=dict(
            heroes=lineage_rankings(window,lineage,heroes,metric=metric)['full'],
            cards=card_rankings(window,lineage,heroes)['full'],
            units=unit_rankings(window,lineage,heroes)['full'])
        ranking=result[view]['heroes']
        chosen={(e['source_run'],e['update']):e for e in window}
        for row in ranking['rows']:
            samples=[]
            samples_unit=[]
            samples_card=[]
            for run,update,weight in zip(ranking['source_runs'],ranking['updates'],ranking['weights']):
                measured=chosen[run,update].get('hero_race_statistics',{}).get(row['hero'],{})
                shares=measured.get('shares')
                if (isinstance(shares,list) and len(shares)==3 and
                    all(isinstance(v,(int,float)) and isfinite(v) and 0<=v<=1 for v in shares)
                    and abs(fsum(shares)-1)<1e-6):samples.append((weight,shares))
                for key,target in (('unit_shares',samples_unit),('card_shares',samples_card)):
                    values=measured.get(key)
                    if (isinstance(values,list) and len(values)==4 and
                        all(isinstance(v,(int,float)) and isfinite(v) and 0<=v<=1 for v in values)
                        and abs(fsum(values)-1)<1e-6):target.append((weight,values))
            row.pop('race_shares',None);row.pop('race_shares_unit',None);row.pop('race_shares_card',None)
            if samples:
                total=fsum(w for w,s in samples)
                row['race_shares']=[fsum(w*s[i] for w,s in samples)/total for i in range(3)]
            if samples_unit:
                total=fsum(w for w,s in samples_unit)
                row['race_shares_unit']=[fsum(w*s[i] for w,s in samples_unit)/total for i in range(4)]
            row['race_points_unit']=len(samples_unit) or len(samples)
            if samples_card:
                total=fsum(w for w,s in samples_card)
                row['race_shares_card']=[fsum(w*s[i] for w,s in samples_card)/total for i in range(4)]
            row['race_points_card']=len(samples_card)
        ranking['composition_points']=len(window)
    if metric=='power':
        objective_views=evaluation_views(evaluations,lineage,heroes,metric='objective')
        for view in result:
            result[view]['heroes_objective']=objective_views[view]['heroes']
    return result

def ranking_candidates(complete, heroes, cross_protocol=False, metric='power'):
    ordered=sorted(complete,key=lambda e:(e.get('steps',0),e.get('update',0)),reverse=True)
    if not ordered:return []
    field='hero_objective_statistics' if metric=='objective' else 'hero_power_statistics'
    expected=set(heroes or ()) or set(ordered[0].get(field) or {})
    if not expected:return []
    candidates=[]
    for e in ordered:
        stats=e.get(field) or {}
        if (not cross_protocol and e.get('suite_id')!=ordered[0].get('suite_id')) or set(stats)!=expected:continue
        if not all(isinstance(v.get('mean'),(float,int)) and isfinite(v['mean'])
                   and (metric=='objective' or v['mean']>=0) and isinstance(v.get('n'),int) and v['n']>0 for v in stats.values()):continue
        candidates.append(e)
        if len(candidates)==10:break
    return candidates

def card_rankings(evaluations,lineage,heroes):
    """The exact hero window/weights; missing telemetry is excluded, never zero."""
    output={}
    for suite in ('full','quick'):
        complete=[e for e in evaluations if e.get('source_run') in lineage and e.get('suite')==suite
                  and e.get('status')=='complete']
        window=ranking_candidates(complete,heroes,True)
        usable=[]
        for w,e in zip(WEIGHTS,window):
            stats=e.get('card_power_statistics',{});shares=stats.get('shares',{})
            if (stats.get('protocol')==CARD_SHARE_PROTOCOL and stats.get('valid_episodes',0)>0
                and shares and all(isinstance(v,(int,float)) and isfinite(v) and 0<=v<=1 for v in shares.values())
                and abs(fsum(shares.values())-1)<1e-8):usable.append((w,e))
        total=fsum(w for w,e in usable);names=sorted({n for w,e in usable for n in e['card_power_statistics']['shares']})
        rows=[dict(name=n,share=fsum(w*e['card_power_statistics']['shares'].get(n,0) for w,e in usable)/total)
              for n in names] if total else []
        rows.sort(key=lambda r:(-r['share'],r['name']))
        for rank,row in enumerate(rows,1):row['rank']=rank
        output[suite]=dict(rows=rows,points=len(usable),window_points=len(window),missing_points=len(window)-len(usable),
            weights=[w/total for w,e in usable],updates=[e['update'] for w,e in usable],
            source_runs=[e['source_run'] for w,e in usable],latest_used_update=usable[0][1]['update'] if usable else None,
            episodes=sum(e['card_power_statistics']['valid_episodes'] for w,e in usable),
            zero_power_episodes=sum(e['card_power_statistics'].get('zero_power_episodes',0) for w,e in usable))
    return output


def unit_rankings(evaluations, lineage, heroes):
    from .unit_composition import PROTOCOL
    # Shared display metadata; keep exact unit IDs separate even for equal names.
    names = unit_display_names()
    output = {}
    for suite in ('full', 'quick'):
        complete = [e for e in evaluations if e.get('source_run') in lineage and e.get('suite') == suite and e.get('status') == 'complete']
        window = ranking_candidates(complete, heroes, True)
        usable = []
        for weight, point in zip(WEIGHTS, window):
            stats = point.get('unit_composition_statistics', {})
            counts = stats.get('counts')
            if stats.get('protocol') == PROTOCOL and stats.get('n', 0) > 0 and isinstance(counts, dict) and all(
                    isinstance(v, (int, float)) and not isinstance(v, bool) and isfinite(v) and v >= 0 for v in counts.values()):
                usable.append((weight, point))
        total = fsum(w for w, e in usable)
        ids = {u for w, e in usable for u in e['unit_composition_statistics']['counts']}
        assets = unit_display_assets()
        rows = [dict(unit=u, name=names.get(u, u), icon=assets.get(u, {}).get('file'), count=fsum(w*e['unit_composition_statistics']['counts'].get(u, 0) for w, e in usable)/total) for u in ids] if total else []
        army = fsum(row['count'] for row in rows)
        rows.sort(key=lambda r: (-r['count'], r['unit']))
        for rank, row in enumerate(rows, 1):
            row.update(rank=rank, share=row['count']/army if army else 0)
        output[suite] = dict(rows=rows, points=len(usable), window_points=len(window),
            missing_points=len(window)-len(usable), weights=[w/total for w, e in usable],
            updates=[e['update'] for w, e in usable], latest_used_update=usable[0][1]['update'] if usable else None,
            episodes=sum(e['unit_composition_statistics']['n'] for w, e in usable))
    return output


@lru_cache(maxsize=1)
def unit_display_names():
    import re
    return {u: re.split(r'\s*/{3}\s*', re.sub(r'<[^>]*>', '', row['name']))[0] for u, row in unit_display_assets().items()}


@lru_cache(maxsize=1)
def unit_display_assets():
    # Unit names/icons come from game data that is not distributed; rankings fall back to unit IDs.
    return {}


def lineage_rankings(evaluations, lineage, heroes, *, metric='power'):
    """User-requested rolling ranking across audited continuation stages."""
    result=rankings(evaluations, lineage[-1], heroes, source_runs=set(lineage), cross_protocol=True,metric=metric)
    for name,suite in result.items():
        candidates = [e for e in evaluations if e.get('source_run') in lineage and e.get('suite') == name
                      and e.get('status') == 'complete' and e.get('hero_race_statistics')]
        composition = max(candidates, key=lambda e:(e.get('steps',0),e.get('update',0)), default=None)
        if composition:
            for row in suite['rows']:
                measured=composition['hero_race_statistics'].get(row['hero'],{})
                shares=measured.get('shares')
                if (isinstance(shares,list) and len(shares)==3
                        and all(isinstance(v,(int,float)) and not isinstance(v,bool) and isfinite(v) and 0<=v<=1 for v in shares)
                        and abs(fsum(shares)-1)<1e-6):
                    row['race_shares']=shares
                for key,target in (('unit_shares','race_shares_unit'),('card_shares','race_shares_card')):
                    values=measured.get(key)
                    if (isinstance(values,list) and len(values)==4
                            and all(isinstance(v,(int,float)) and not isinstance(v,bool) and isfinite(v) and 0<=v<=1 for v in values)
                            and abs(fsum(values)-1)<1e-6):
                        row[target]=values
            suite['composition']={key:composition.get(key) for key in ('update','completed_at','source_run')}
    return result


def rankings(evaluations, run, heroes, *, source_runs=None, cross_protocol=False, metric='power'):
    output={}
    field='hero_objective_statistics' if metric=='objective' else 'hero_power_statistics'
    allowed_runs={run} if source_runs is None else source_runs
    for suite in ('full','quick'):
        complete=[e for e in evaluations if e.get('source_run') in allowed_runs and e.get('suite')==suite
                  and e.get('status')=='complete']
        latest=max(complete,key=lambda e:(e.get('steps',0),e.get('update',0)),default=None)
        result=dict(metric='objective' if metric=='objective' else 'round15_bonus_power',suite=suite,rows=[],points=0,
                    latest_update=latest.get('update') if latest else None)
        output[suite]=result
        if not latest:continue
        expected=set(heroes or ()) or set(latest.get(field) or {})
        if not expected:continue
        candidates=ranking_candidates(complete,heroes,cross_protocol,metric)
        if not candidates:continue
        weights=WEIGHTS[:len(candidates)];total=fsum(weights)
        rows=[]
        for hero in sorted(expected):
            score=fsum(w*e[field][hero]['mean'] for w,e in zip(weights,candidates))/total
            rows.append(dict(hero=hero,score=score,latest=candidates[0][field][hero]['mean'],
                             episodes=sum(e[field][hero]['n'] for e in candidates)))
        rows.sort(key=lambda row:(-row['score'],row['hero']))
        best=rows[0]['score']
        rank=0;previous=None
        for i,row in enumerate(rows,1):
            if row['score']!=previous:rank=i
            row.update(rank=rank,percent=100*row['score']/best if best>0 else 0)
            previous=row['score']
        result.update(rows=rows,points=len(candidates),suite_id=latest.get('suite_id'),
                      updates=[e['update'] for e in candidates],weights=[w/total for w in weights],
                      source_runs=[e['source_run'] for e in candidates],
                      suite_ids=[e.get('suite_id') for e in candidates],
                      power_protocols=[e.get('power_metrics_protocol','legacy') for e in candidates],
                      inherited_points=sum(e['source_run']!=run for e in candidates),
                      latest_used_update=candidates[0]['update'])
    return output
