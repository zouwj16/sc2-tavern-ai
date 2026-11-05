"""Run-local evaluation scope, shared by frozen evaluators and history readers.

Original evaluation episodes are immutable. Historical scoped scores are
recomputed from the measured subset, including every aggregate and attribution.
"""
import hashlib
import json
from pathlib import Path

FILE = 'evaluation_scope.json'


def identity(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def normalize(value):
    if not value:return None
    heroes = value.get('heroes')
    if (value.get('version') != 1 or not isinstance(heroes, list) or len(heroes) != 1
            or not isinstance(heroes[0], str) or not heroes[0].strip()):
        raise ValueError('Evaluation scope requires one specialist hero')
    return dict(version=1, heroes=heroes)


def read(run):
    path = Path(run)/FILE
    return normalize(json.loads(path.read_text('utf-8-sig'))) if path.exists() else None


def configure(config, scope):
    if not scope:return config
    # Hero selection must never change the task's total evaluation budget.
    return dict(config, hero=scope['heroes'][0], hero_pool=None)


def initialize(run, config, plan=None):
    """Pin a new task's fixed-hero scope before its first evaluation."""
    hero = config.get('hero')
    probabilities = (plan or {}).get('permanent', {}).get('hero_probabilities', {})
    if not hero and len(probabilities) == 1:
        name, probability = next(iter(probabilities.items()))
        if probability == 1:hero = name
    if not hero:return None
    from .monitoring import atomic_json
    scope = normalize(dict(version=1, heroes=[hero]))
    path = Path(run)/FILE
    if path.exists() and read(run) != scope:raise ValueError('Existing evaluation scope differs')
    atomic_json(path, scope)
    return scope


def projection_key(row, scope):
    selected = [e for e in row.get('episodes', []) if e.get('hero') in scope['heroes']]
    return identity(dict(scope=scope, episodes=selected, metadata={k:row.get(k) for k in
        ('update','steps','suite','suite_id','checkpoint','completed_at','wall_seconds','policy','card_pool',
         'live_rules_revision','confidence_scope','sampling_protocol','training_kind','evaluation_role',
         'evaluation_case_id')}, source_episodes=len(row.get('episodes', []))))


def cache_result(run, row):
    """Compute once in the numerical producer, never in the lightweight UI."""
    scope = read(run)
    if not scope or row.get('status') != 'complete':return
    from .monitoring import atomic_json
    folder = Path(run)/'evaluation-scope-cache'
    folder.mkdir(exist_ok=True)
    target = folder/(projection_key(row, scope)+'.json')
    if not target.exists():
        value = project(row, scope)
        atomic_json(target, {k:v for k,v in value.items() if k != 'episodes'})


def project(row, scope, cache=None):
    if not scope or row.get('status') != 'complete':return row
    # A specialist producer already measured exactly this population. Its
    # summaries remain valid after episode details are compacted into cases;
    # no numerical projection or separate cache is needed in the UI.
    cases = row.get('episodes') or row.get('cases') or row.get('evaluation_cases')
    if (cases and len(cases) == row.get('statistics', {}).get('n')
            and all(case.get('hero') in scope['heroes'] for case in cases)):
        return dict(row, evaluation_scope=scope)
    if cache is not None:
        path = Path(cache)/(projection_key(row, scope)+'.json')
        if not path.is_file():raise ValueError('Scoped statistics cache missing; refresh from original episodes')
        return json.loads(path.read_text('utf8'))
    episodes = row.get('episodes')
    if not episodes:raise ValueError('Scoped history requires original evaluation episodes')
    selected = [e for e in episodes if e.get('hero') in scope['heroes']]
    if not selected:raise ValueError('Evaluation has no measured specialist episodes')
    # Rebuild all public metrics; never retain all-hero CI, rounds or card shares.
    metadata = {k:row[k] for k in ('update','steps','suite','checkpoint','completed_at','wall_seconds',
        'policy','card_pool','live_rules_revision','confidence_scope','sampling_protocol',
        'training_kind','evaluation_role','evaluation_budget') if k in row}
    cases = [dict(seed=e['seed'], hero=e['hero'], packs=e['packs']) for e in selected]
    metadata.update(evaluation_scope=scope, per_hero=len(selected), evaluation_cases=cases,
        evaluation_case_id=identity(cases),
        suite_id=identity(dict(scope=scope, policy=row.get('policy'), card_pool=row.get('card_pool'),
            power_metrics_protocol=row.get('power_metrics_protocol'), sampling_protocol=row.get('sampling_protocol'))),
        scope_source=dict(suite_id=row.get('suite_id'), evaluation_case_id=row.get('evaluation_case_id'),
                          episodes=len(episodes), selected_episodes=len(selected)))
    from .evaluation_metrics import evaluation_result
    # Preserve completed historical 15-round publications when selecting a hero.
    from sc2shop.rounds import TRAINING_ROUNDS
    horizon = 15 if {int(r) for r in episodes[0]['rounds']} == set(range(1, 16)) else TRAINING_ROUNDS
    return evaluation_result(selected, expected_rounds=horizon, strict=(row.get('publication') or {}).get('complete', False), **metadata)
