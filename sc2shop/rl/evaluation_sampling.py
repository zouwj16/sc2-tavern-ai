"""Fresh, balanced evaluation draws; persisted before any policy is run.

The protocol ID describes the distribution, while case_id identifies the
actual draws. A retry reuses its event manifest; a new event draws new seeds.
"""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import secrets

from sc2shop.native.heroes import SUPPORTED_NAMES as SUPPORTED_HEROES, supported_names

GAMES_PER_HERO = 64
DEFAULT_BUDGET = GAMES_PER_HERO * len(SUPPORTED_HEROES)
PROTOCOL = 'fresh-random-total-budget-v2'


def budget(config):
    count = config.get('eval_full_episodes', config.get('eval_episodes', default_budget(config)))
    if type(count) is not int or count < 1:
        raise ValueError('Evaluation total episode budget must be a positive integer')
    return count


def default_budget(profile):
    # A specialist spends the entire roster budget on its selected hero.
    return DEFAULT_BUDGET


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':')).encode()).hexdigest()


def protocol(config, name='full'):
    heroes = list(supported_names(config))
    if not heroes or len(heroes) != len(set(heroes)):
        raise ValueError('Random hero evaluation requires a nonempty unique hero scope')
    from sc2shop.native.heroes import NAMES
    if not set(heroes) <= set(NAMES):
        raise ValueError('Unknown evaluation hero')
    from sc2shop.native.combat_power import PROTOCOL as power_protocol
    count = budget(config)
    result = dict(name=name, sampling_protocol=PROTOCOL, policy='argmax',
                  heroes=heroes, per_hero=count//len(heroes) if count%len(heroes)==0 else None, count=count,
                  allocation='balanced; random remainder heroes per event',
                  fixed_hero=bool(config.get('hero')), fixed_packs=config.get('packs'),
                  interventions=config.get('interventions'), power_metrics_protocol=power_protocol,
                  confidence_scope='fresh environment seeds for ONE trained model, not training-seed uncertainty')
    result['id'] = digest(result)
    return result


def draw(config, name='full', *, entropy=None, excluded=(), final=False):
    from sc2shop.native.heroes import hero_for_seed
    from sc2shop.rl.evaluation import packs_for_seed
    spec = protocol(config, name)
    entropy = secrets.token_hex(32) if entropy is None else str(entropy)
    rng = random.Random(entropy)
    targets = dict.fromkeys(spec['heroes'], spec['count']//len(spec['heroes']))
    for hero in rng.sample(spec['heroes'], spec['count']%len(spec['heroes'])):
        targets[hero] += 1
    queues = {hero: [] for hero in spec['heroes']}
    used = set(excluded)
    low, high = (1_000_000_000, 2_000_000_000) if final else (100_000_000, 1_000_000_000)
    while any(len(rows) < targets[hero] for hero,rows in queues.items()):
        seed = rng.randrange(low, high)
        if seed in used:
            continue
        hero = spec['heroes'][0] if spec['fixed_hero'] else hero_for_seed(seed, spec['heroes'])
        if len(queues[hero]) == targets[hero]:
            continue
        queues[hero].append(seed)
        used.add(seed)
    cases = [dict(hero=hero, seed=queues[hero][i], packs=list(spec['fixed_packs'] or packs_for_seed(queues[hero][i])))
             for i in range(max(targets.values())) for hero in spec['heroes'] if i < targets[hero]]
    result = dict(spec, cases=cases, entropy=entropy, protocol_id=spec['id'],
                  hero_case_counts=targets,
                  sampling='fixed total episode budget; balanced fresh seeds; retries reuse the saved event',
                  final=final)
    result['case_id'] = digest(cases)
    # Legacy caches key on suite.id, so it must identify the actual cases.
    result['id'] = result['case_id']
    return result


@contextmanager
def _locked(path):
    with path.open('a+b') as handle:
        if os.name == 'nt':
            import msvcrt
            handle.seek(0); handle.write(b'0'); handle.flush(); handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == 'nt':
                handle.seek(0); msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


def saved_suite(run, event, config, name='full', *, final=False):
    """Persist one immutable event and exclude all earlier draws in this run."""
    from sc2shop.rl.monitoring import atomic_json
    folder = Path(run)/'evaluation-cases'
    folder.mkdir(parents=True, exist_ok=True)
    target = folder/(digest(str(event))+'.json')
    spec = protocol(config, name)
    with _locked(folder/'.lock'):
        if target.exists():
            prior = json.loads(target.read_text('utf8'))
            if prior['protocol_id'] != spec['id'] or prior.get('final') != final:
                raise ValueError('Evaluation event already exists with a different protocol')
            if digest(prior['cases']) != prior['case_id']:
                raise ValueError('Evaluation event cases were altered')
            return prior
        excluded = set()
        for path in folder.glob('*.json'):
            prior = json.loads(path.read_text('utf8'))
            excluded.update(case['seed'] for case in prior['cases'])
        value = draw(config, name, excluded=excluded, final=final)
        value.update(event=str(event), manifest=str(target.resolve()))
        atomic_json(target, value)
        return value


def prepare_job(job, config):
    """Used at the dispatcher boundary, including for old frozen trainers."""
    if job.get('preserve_cases') is True:
        # Explicit historical recollection/paired diagnostics are not new
        # monitoring points and must replay their recorded cases verbatim.
        return job
    from .evaluation_scope import read, configure
    scope = read(job['run'])
    config = configure(config, scope)
    if not config.get('hero') and not config.get('hero_pool'):
        return job
    if job['suite'].get('sampling_protocol') == PROTOCOL:
        if digest(job['suite']['cases']) != job['suite']['case_id']:
            raise ValueError('Submitted evaluation cases were altered')
        if job['suite'].get('protocol_id') == protocol(config, job['suite']['name'])['id']:
            return job
    name = job['suite']['name']
    # Scope/budget changes cannot overwrite an older event's saved cases.
    event = protocol(config, name)['id']+f'-{name}-u{job["update"]}'
    suite = saved_suite(job['run'], event, config, name)
    return dict(job, suite=suite)


def metadata(suite):
    if suite.get('sampling_protocol') != PROTOCOL:
        return {}
    return dict(suite_id=suite['protocol_id'], evaluation_case_id=suite['case_id'],
                sampling_protocol=PROTOCOL, per_hero=suite['per_hero'], policy=suite['policy'],
                evaluation_budget=suite['count'], hero_case_counts=suite['hero_case_counts'],
                evaluation_cases=suite['cases'], evaluation_case_manifest=suite.get('manifest'))
