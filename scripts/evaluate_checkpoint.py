"""Full CUDA evaluation of one or more GPU policy checkpoints.

Every checkpoint plays the same paired cases (seed, hero, expansion packs) with
argmax actions on the formal card pool and permanent scoring. Rules come from a
run directory (its published evaluation rules included) or, for a standalone
checkpoint such as a released student, from an environment config. Results are
written to --output (summary.json, cases.json and one file per checkpoint) and
never to a run's dashboard curve, so a running job is not affected.

    python scripts/evaluate.py checkpoint --root . --checkpoint models/student.pt --output runs/eval-student
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sc2shop.rl.evaluation_sampling import default_budget


def run_profile(run):
    from sc2shop.rl.evaluation_scoring import evaluation_profile
    config = run/'gpu_config.json'
    environment = json.loads(config.read_text('utf8'))['environment'] if config.exists() else \
        json.loads((run/'config.json').read_text('utf8'))
    return evaluation_profile(environment, run)


def teacher_config(run):
    """Read and verify the run's frozen mixture, never the current registry."""
    config = json.loads((run/'gpu_config.json').read_text('utf8'))
    teachers = config.get('teachers', [])
    scales = config.get('router_scales', [])
    if not teachers or len(scales) != 4 or len(teachers) < 4:
        raise ValueError('Teacher-mixture evaluation requires a frozen four-base-teacher distillation run')
    for entry in teachers:
        path = Path(entry['checkpoint'])
        expected = entry.get('sha256')
        if not expected or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Teacher checksum missing or changed: {path}')
    return config


def print_summary(name, result):
    compact = {key: value for key, value in result.items() if key not in ('heroes', 'teacher_mixture')}
    if 'heroes' in result: compact['hero_count'] = len(result['heroes'])
    if 'teacher_mixture' in result: compact['teacher_count'] = len(result['teacher_mixture']['teachers'])
    print(json.dumps(dict(name=name, **compact)), flush=True)


def cap_observation_round(observation, cap):
    """Change only the network's current-round feature, encoded as log1p(r)*.2."""
    features = observation[0].clone()
    features[:, 0].clamp_(max=math.log1p(cap) * .2)
    return (features, *observation[1:])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', type=Path, required=True, help='data root holding resource locks and caches')
    p.add_argument('--run', type=Path, help='run directory; supplies rules and resolves relative --checkpoint names')
    p.add_argument('--environment', default='configs/training/distill_environment.json',
                   help='repository-relative environment config, used when --run is omitted')
    p.add_argument('--checkpoint', action='append',
                   help='checkpoint path, or a file name inside --run (default best.pt; repeatable)')
    p.add_argument('--teacher-mixture', action='store_true',
                   help='also evaluate the run\'s checksum-verified frozen teacher mixture on the same cases')
    p.add_argument('--episodes', type=int, help='default: 64 games for each evaluated hero')
    from sc2shop.native.heroes import SUPPORTED_NAMES
    p.add_argument('--hero', action='append', choices=SUPPORTED_NAMES,
                   help='optional diagnostic subset (repeatable); requires a separate explicit --output')
    p.add_argument('--seed', type=int, default=1)
    from sc2shop.rounds import TRAINING_ROUNDS
    p.add_argument('--rounds', type=int, default=TRAINING_ROUNDS,
                   help='evaluation episode length; extra rounds report power while J keeps its trained weights')
    p.add_argument('--observation-round-cap', type=int,
                   help='cap only the current-round network input; actual rounds, masks and scoring advance normally')
    p.add_argument('--benchmark-iterations', type=int, default=0,
                   help='optional warmed, synchronized policy-call timing on identical initial observations')
    p.add_argument('--gpu', type=int, help='idle GPU index; default selects one')
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    if a.rounds < 1:
        p.error('--rounds must be a positive integer')
    if a.observation_round_cap is not None and a.observation_round_cap < 1:
        p.error('--observation-round-cap must be a positive integer')
    if a.benchmark_iterations < 0:
        p.error('--benchmark-iterations must be nonnegative')
    if a.hero and a.output is None:
        p.error('--hero requires an explicit --output for the diagnostic subset')
    if a.teacher_mixture and a.run is None:
        p.error('--teacher-mixture requires --run')
    if a.teacher_mixture and a.observation_round_cap is not None:
        p.error('--observation-round-cap requires checkpoint-only evaluation')
    if a.run is None and not a.checkpoint:
        p.error('give --run and/or --checkpoint')
    checkpoints = [Path(c) if a.run is None or Path(c).is_absolute() else a.run/c for c in (a.checkpoint or ['best.pt'])]
    for path in checkpoints:
        if not path.is_file(): raise FileNotFoundError(path)
    if len({path.stem for path in checkpoints}) != len(checkpoints):
        p.error('checkpoint file stems must be unique within one output directory')
    if a.teacher_mixture and any(path.stem == 'teacher' for path in checkpoints):
        p.error('teacher is reserved as an output name with --teacher-mixture')
    a.mixture_config = teacher_config(a.run) if a.teacher_mixture else None
    if a.output is None:
        if a.run is None: p.error('--output is required without --run')
        a.output = a.run/'checkpoint_evaluations'/f'{"-".join(c.stem for c in checkpoints)}-seed{a.seed}'
    if a.run is not None:
        profile = run_profile(a.run)
    else:
        from sc2shop.distillation.environment import load_formal_environment
        profile = load_formal_environment(ROOT, a.environment)
    if a.hero:
        profile = dict(profile, hero='', hero_pool=list(dict.fromkeys(a.hero)))
    from sc2shop.launching.resources import inspect_host, choose, reserve
    if a.episodes is None: a.episodes = default_budget(profile)
    plan = choose(inspect_host(lock_root=a.root), 'train', None if a.gpu is None else [a.gpu])
    with reserve(a.root, plan):
        os.environ['CUDA_VISIBLE_DEVICES'] = plan['gpus'][0]['uuid']
        os.sched_setaffinity(0, set(plan['learner_cpus']))
        evaluate(a, profile, checkpoints)
    print(a.output/'summary.json')


def evaluate(a, profile, checkpoints):
    import torch
    torch.set_num_threads(1)
    import jax
    import numpy as np
    from sc2shop.gpu.runtime import DeviceStorage
    from sc2shop.gpu.evaluation import FullEvaluator, device_options
    from sc2shop.gpu.distillation import student, DistillationLearner
    from sc2shop.gpu.hero_scope import balanced_heroes, validate_model_scope
    from sc2shop.native.rules import default_packs
    from sc2shop.rl.evaluation_metrics import evaluation_result
    from sc2shop.rl.monitoring import atomic_json
    from sc2shop.rounds import TRAINING_ROUNDS, final_round_value
    a.output.mkdir(parents=True, exist_ok=True)
    profile.pop('policy_descriptors', None)
    build = a.output/'kernels'
    device = evaluator = descriptors = None
    seeds = np.random.default_rng(a.seed).choice(2**31-1, size=a.episodes, replace=False).tolist()
    cases = [seeds, balanced_heroes(profile, a.episodes), [sum(1 << p for p in default_packs(s)) for s in seeds]]
    round_cap = getattr(a, 'observation_round_cap', None)
    episode_rounds = getattr(a, 'rounds', TRAINING_ROUNDS)
    objective_rounds = min(episode_rounds, TRAINING_ROUNDS)
    atomic_json(a.output/'cases.json', dict(seed=a.seed, cases=cases, profile=profile,
                                          observation_round_cap=round_cap, evaluation_rounds=episode_rounds,
                                          objective_rounds=objective_rounds))
    summary = {}
    for path in checkpoints:
        started = time.perf_counter()
        ck = torch.load(path, map_location='cpu', weights_only=False)
        validate_model_scope(ck['model'], profile)
        encoding = ck['architecture'].get('observation_encoding', 'descriptors')
        if device is None or encoding != device.unit_encoding:
            device = DeviceStorage(a.episodes, build, episode_rounds=episode_rounds,
                                   **device_options(dict(profile, gpu_observation_encoding=encoding)))
            evaluator = FullEvaluator(device, build, profile)
            descriptors = device.tables['policy_descriptors'].clone()
        table = ck['architecture'].get('policy_descriptors')
        device.tables['policy_descriptors'].copy_(
            torch.as_tensor(table, device=device.state.device) if table is not None else descriptors)
        learner = DistillationLearner(student(device, ck['architecture']))
        # A full PPO checkpoint keeps the evaluated JAX parameters under jax_learner.
        learner.restore({'params': ck['jax_learner']['params'] if 'jax_learner' in ck else ck['model']})

        def predict(obs):
            if round_cap is not None:
                obs = cap_observation_round(obs, round_cap)
            return tuple(torch.utils.dlpack.from_dlpack(x)
                         for x in learner.predict(learner.params, *(jax.dlpack.from_dlpack(t) for t in obs)))
        episodes, timing = evaluator.run(cases, predict)
        result = evaluation_result(episodes, strict=True, expected_rounds=episode_rounds, suite='full', policy='argmax', card_pool='formal',
            evaluation_role='checkpoint', evaluation_backend='cuda',
            evaluation_heroes=sorted({e['hero'] for e in episodes}),
            evaluation_scoring_protocol=profile['evaluation_scoring_protocol'],
            live_rules_revision=profile['live_rules_effective']['revision'], checkpoint=str(path),
            checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), observation_round_cap=round_cap,
            evaluation_rounds=episode_rounds, objective_rounds=objective_rounds)
        atomic_json(a.output/(path.stem+'.json'), result)
        summary[path.stem] = dict(objective=result['statistics']['mean'], final_power=final_round_value(result['rounds'])['mean'],
                                  seconds=time.perf_counter()-started, timing=timing, n=len(episodes), checkpoint=str(path),
                                  heroes=result['evaluation_heroes'])
        summary[path.stem]['observation_round_cap'] = round_cap
        summary[path.stem]['evaluation_rounds'] = episode_rounds
        summary[path.stem]['objective_rounds'] = objective_rounds
        iterations=getattr(a,'benchmark_iterations',0)
        if iterations:
            device.reset(*(torch.as_tensor(x,device=device.state.device,dtype=dtype)
                           for x,dtype in zip(cases,(torch.int64,torch.int32,torch.int32))))
            observation=device.observe()
            predict(observation);torch.cuda.synchronize()
            elapsed=[]
            for _ in range(iterations):
                tick=time.perf_counter()
                predict(observation);torch.cuda.synchronize()
                elapsed.append((time.perf_counter()-tick)*1000)
            summary[path.stem]['inference_benchmark']=dict(
                protocol='warmed-synchronized-policy-call-v1',batch=a.episodes,
                observations='initial paired cases',iterations=iterations,
                mean_ms=float(np.mean(elapsed)),median_ms=float(np.median(elapsed)),
                p95_ms=float(np.quantile(elapsed,.95)))
        atomic_json(a.output/'summary.json', summary)
        print_summary(path.stem, summary[path.stem])
        del predict, learner
    if getattr(a, 'mixture_config', None):
        from sc2shop.gpu.merged_distillation import Router
        from sc2shop.gpu.distillation_router import SparseRouter
        config = a.mixture_config
        # The mixture uses the environment descriptors, not a student's optional table.
        device.tables['policy_descriptors'].copy_(descriptors)
        started = time.perf_counter()
        router = Router(device, config['teachers'], config['router_scales'])
        if config.get('router_backend') == 'sparse':
            router = SparseRouter(router, config.get('router_chunk', 512))
        router.reset(a.episodes)
        episodes, timing = evaluator.run(cases, router)
        result = evaluation_result(episodes, strict=True, expected_rounds=episode_rounds, suite='full', policy='argmax', card_pool='formal',
            evaluation_role='teacher-mixture', evaluation_backend='cuda',
            evaluation_heroes=sorted({e['hero'] for e in episodes}),
            evaluation_scoring_protocol=profile['evaluation_scoring_protocol'],
            live_rules_revision=profile['live_rules_effective']['revision'],
            evaluation_rounds=episode_rounds, objective_rounds=objective_rounds)
        result['teacher_mixture'] = {key: config.get(key) for key in
                                    ('teachers', 'router_scales', 'router_backend', 'router_chunk')}
        atomic_json(a.output/'teacher.json', result)
        summary['teacher'] = dict(objective=result['statistics']['mean'],
            final_power=final_round_value(result['rounds'])['mean'], seconds=time.perf_counter()-started,
            timing=timing, n=len(episodes), heroes=result['evaluation_heroes'],teacher_mixture=result['teacher_mixture'])
        atomic_json(a.output/'summary.json', summary)
        print_summary('teacher', summary['teacher'])


if __name__ == '__main__': main()
