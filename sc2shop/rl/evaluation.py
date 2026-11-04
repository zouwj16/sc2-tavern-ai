"""Frozen validation suites, case statistics and paired comparisons."""
import hashlib
import itertools
import json
import random

import numpy as np


def packs_for_seed(seed):
    rng = random.Random(int(seed) ^ 0x5041434b)
    return tuple([1,2,3,rng.choice([4,5,6])] + sorted(rng.sample(range(7,13),2)))


def make_suite(name, count, base_seed, fixed_packs=None, policy='argmax', hero_pool=None, interventions=None, fixed_hero=None):
    # The action rule is part of the protocol: it changes the suite id, so
    # argmax and sampled scores never share a curve or a best checkpoint.
    if count < 1: raise ValueError('Evaluation suite cannot be empty')
    if policy not in ('argmax', 'seeded_stochastic'): raise ValueError('Unknown evaluation policy: '+str(policy))
    if fixed_hero:
        from sc2shop.native.heroes import NAMES
        if fixed_hero not in NAMES or hero_pool:
            raise ValueError('Choose one known fixed hero or a hero cohort')
    if hero_pool:
        from sc2shop.native.heroes import supported_names
        if len(set(hero_pool)) != len(hero_pool) or set(hero_pool) != set(supported_names()):
            raise ValueError('Hero evaluation requires the complete supported hero set')
        if fixed_packs or policy != 'argmax':
            raise ValueError('Hero evaluation uses argmax with random expansion packs')
        from .evaluation_sampling import draw
        return draw(dict(hero_pool=hero_pool,packs=None,interventions=interventions,eval_full_episodes=count),
                    name,entropy='explicit-fixed-diagnostic-'+str(base_seed))
    if fixed_packs:
        seeds = list(range(base_seed, base_seed+count))
    else:
        # Round-robin over all 45 combinations, without hand-selecting easy seeds.
        groups = sorted({(1,2,3,a,b,c) for a in (4,5,6) for b,c in itertools.combinations(range(7,13),2)})
        # Interleave the three expansion families, rather than starting with 15
        # combinations from the same family in a small monitoring suite.
        pair_order = [0, 9, 14, 5, 12, 2, 7, 10, 4, 8, 13, 1, 3, 6, 11]
        groups = [groups[j*15+i] for i in pair_order for j in range(3)]
        queues = {g: [] for g in groups}; needed = (count+44)//45
        seed = base_seed
        while min(map(len, queues.values())) < needed:
            g = packs_for_seed(seed)
            if len(queues[g]) < needed: queues[g].append(seed)
            seed += 1
        seeds = [queues[groups[i%45]][i//45] for i in range(count)]
    cases = [dict(seed=s, packs=list(fixed_packs or packs_for_seed(s))) for s in seeds]
    suite = dict(name=name, cases=cases, sampling='fixed stratified expansion cases',
                 policy=policy, confidence_scope='environment seeds for ONE trained model, not training-seed uncertainty')
    from ..native.combat_power import PROTOCOL
    suite['power_metrics_protocol'] = PROTOCOL
    if fixed_hero:
        for case in cases: case['hero'] = fixed_hero
        suite['sampling'] = 'one fixed hero; frozen stratified expansion cases'
    if interventions:
        from ..native.interventions import normalize
        suite['interventions'] = normalize(interventions)
    suite['id'] = hashlib.sha256(json.dumps(suite, sort_keys=True).encode()).hexdigest()
    return suite


def validate_cases(suite, episodes):
    if len(episodes) != len(suite['cases']):
        raise ValueError('Evaluation case count differs from suite')
    for case, episode in zip(suite['cases'], episodes):
        for key in ('seed', 'packs', 'hero'):
            if case.get(key) != episode.get(key):
                raise ValueError('Suite ' + key + ' does not match actual reset')


def statistics(scores, seed=5107):
    x = np.asarray(scores, dtype=np.float64)
    if not len(x) or not np.isfinite(x).all(): raise ValueError('Scores must be nonempty and finite')
    # Case-level percentile bootstrap; at n=1 uncertainty is unidentifiable.
    ci = [None, None]
    if len(x) > 1:
        rng = np.random.RandomState(seed)
        means = x[rng.randint(0, len(x), size=(2000, len(x)))].mean(1)
        ci = np.quantile(means, [.025,.975]).tolist()
    ordered = np.sort(x)
    qlo, qhi = len(x)*.25, len(x)*.75
    weights = np.maximum(0., np.minimum(np.arange(len(x))+1, qhi)-np.maximum(np.arange(len(x)), qlo))
    return dict(n=len(x), mean=float(x.mean()), std=float(x.std(ddof=1)) if len(x)>1 else None,
                median=float(np.median(x)), p10=float(np.quantile(x,.1)), min=float(x.min()), max=float(x.max()),
                iqm=float(np.sum(ordered*weights)/weights.sum()), ci_low=ci[0], ci_high=ci[1])


def paired_comparison(episodes, baseline):
    if len({e['seed'] for e in episodes}) != len(episodes): raise ValueError('Duplicate policy seeds')
    keyed = {e['seed']:e for e in baseline}
    if len(keyed) != len(baseline): raise ValueError('Duplicate baseline seeds')
    deltas, ratios = [], []
    for e in episodes:
        if e['seed'] not in keyed: raise ValueError('Missing paired baseline case')
        b = keyed[e['seed']]
        if e.get('hero') != b.get('hero'): raise ValueError('Paired cases have different heroes')
        if e['packs'] != b['packs']: raise ValueError('Paired cases have different packs')
        deltas.append(e['objective']-b['objective'])
        if b['objective'] > 0: ratios.append(e['objective']/b['objective'])
    stat = statistics(deltas)
    return dict(mean_delta=stat['mean'], ci_low=stat['ci_low'], ci_high=stat['ci_high'],
                fraction_better=float(np.mean(np.asarray(deltas)>0)),
                fraction_tied=float(np.mean(np.asarray(deltas)==0)),
                mean_ratio=float(np.mean(ratios)) if ratios else None, ratio_cases=len(ratios), n=len(deltas))


def evaluation_configuration(state):
    if state.get('live_rules'):
        from .live_rules import evaluation_config
        config = evaluation_config(state)
    else:
        config = dict(state['config'])
    # Critic-only reward decomposition is unnecessary in read-only evaluation.
    if 'reward_components' in config: config['reward_components'] = None
    from .evaluation_pool import formal_pool
    return formal_pool(config)

