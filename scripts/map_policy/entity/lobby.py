"""Entity hero registry and evaluated lobby preferences; independent of old V4."""
import math
from pathlib import Path
from sc2shop.native.heroes import IDS, SUPPORTED_NAMES
from sc2shop.rl.dashboard_rankings import rankings
from ..v4.adapters.source import function_body


def evaluated_ranking(evaluations, update):
    if not evaluations or max(e['update'] for e in evaluations)!=update:
        raise ValueError('Ranking must end at the exported student update')
    runs={e['source_run'] for e in evaluations}
    if len(runs)!=1:
        raise ValueError('Expected a single frozen student run')
    for e in evaluations:
        stats=e['hero_objective_statistics']
        if (e['status']!='complete' or e['suite']!='full' or e['policy']!='argmax'
            or e['card_pool']!='formal' or e['completion_rate']!=1 or e['failures']
            or not set(SUPPORTED_NAMES)<=set(stats)<=set(IDS)
            or any(v['n']!=64 or not math.isfinite(v['mean']) for v in stats.values())):
            raise ValueError(f'Each ranking point must contain all {len(SUPPORTED_NAMES)} supported heroes, 64 complete episodes each')
    active=[dict(e,hero_objective_statistics={name:e['hero_objective_statistics'][name] for name in SUPPORTED_NAMES}) for e in evaluations]
    result=rankings(active,next(iter(runs)),list(SUPPORTED_NAMES),cross_protocol=True,metric='objective')['full']
    if result['latest_used_update']!=update or len(result['rows'])!=len(SUPPORTED_NAMES):
        raise ValueError('Incomplete ranking')
    result['source_evaluations']=[dict(file=e['source_file'],sha256=e['source_sha256'],update=e['update']) for e in evaluations]
    result['purpose']='Native offered-hero preference, using development objective J; not a cross-race raw-power strength claim'
    return result


def preferred_hero():
    text=Path(__file__).parents[1].joinpath('v4/adapters/lobby.galaxy.in').read_text('utf8')
    body=function_body(text,'N4PreferredHero')[2]
    for old,new in (('%44',f'%{len(SUPPORTED_NAMES)}'),('model<=44',f'model<={len(IDS)}'),('rank<=44',f'rank<={len(IDS)}')):
        if body.count(old)!=1:
            raise ValueError('Legacy lobby boundary changed: '+old)
        body=body.replace(old,new)
    return body


def registry(identities, ranking, *, rank_constants=False):
    rows={r['hero']:r for r in ranking['rows']}
    if not set(SUPPORTED_NAMES)<=set(rows)<=set(IDS) or set(identities)!=set(IDS):
        raise ValueError('Incomplete hero identities/ranking')
    lines=['void N5HeroRegistry () {']
    for name,index in IDS.items():
        for enum in identities[name]:
            key='IntToString('+enum+')'
            lines.append(f'DataTableSetInt(true,"N4/hero/"+{key},{index});')
            enabled=name in SUPPORTED_NAMES
            rank=f'c_sc2nnHeroRank{index}' if rank_constants and enabled else str(rows[name]['rank'] if enabled else 0)
            lines.append(f'DataTableSetInt(true,"N4/rank/"+{key},{rank});')
            lines.append(f'DataTableSetBool(true,"N4/enabled/"+{key},{str(enabled).lower()});')
    for i,row in enumerate(r for r in ranking['rows'] if r['hero'] in SUPPORTED_NAMES):
        lines.append(f'DataTableSetInt(true,"N4/test-hero/{i}",{IDS[row["hero"]]});')
    return '\n'.join(lines+['}'])+'\n'


def apply_preferences(runtime, config, ranking, identities, symbols, map_source):
    """Replace the existing AI registry and its independent config for this actor."""
    import re
    from .fixture_runtime import replace
    from ..v4.adapters.source import resolve_identifiers
    rows={row['hero']:row for row in ranking['rows']}
    if (len(ranking['rows'])!=len(SUPPORTED_NAMES) or set(rows)!=set(SUPPORTED_NAMES)
            or {r['rank'] for r in rows.values()}!=set(range(1,len(SUPPORTED_NAMES)+1))):
        raise ValueError('Expected one measured preference rank for every supported hero')
    for name,index in IDS.items():
        if name not in rows:continue
        line=f'const int c_sc2nnHeroRank{index} = {rows[name]["rank"]}; // {name}'
        pattern=rf'(?m)^const int c_sc2nnHeroRank{index} = \d+;[^\r\n]*'
        config,count=re.subn(pattern,lambda m:line,config)
        if count>1:raise ValueError('Duplicate hero preference constant')
        if not count:config+='\n'+line+'\n'
    config=re.sub(r'(?m)^// 英雄偏好排名[^\r\n]*',
        f'// 英雄偏好排名：本次学生截至更新 {ranking["latest_used_update"]} 的完整开发评估窗口。',config)
    body=resolve_identifiers(registry(identities,ranking,rank_constants=True),symbols,map_source+'\n'+runtime+'\n'+config)
    runtime=replace(runtime,'N5HeroRegistry',body)
    return runtime,config
