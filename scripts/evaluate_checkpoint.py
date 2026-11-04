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
import json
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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', type=Path, required=True, help='data root holding resource locks and caches')
    p.add_argument('--run', type=Path, help='run directory; supplies rules and resolves relative --checkpoint names')
    p.add_argument('--environment', default='configs/training/distill_environment.json',
                   help='repository-relative environment config, used when --run is omitted')
    p.add_argument('--checkpoint', action='append',
                   help='checkpoint path, or a file name inside --run (default best.pt; repeatable)')
    p.add_argument('--episodes', type=int, help='default: 64 games for each evaluated hero')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--gpu', type=int, help='idle GPU index; default selects one')
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    if a.run is None and not a.checkpoint:
        p.error('give --run and/or --checkpoint')
    checkpoints = [Path(c) if a.run is None or Path(c).is_absolute() else a.run/c for c in (a.checkpoint or ['best.pt'])]
    for path in checkpoints:
        if not path.is_file(): raise FileNotFoundError(path)
    if a.output is None:
        if a.run is None: p.error('--output is required without --run')
        a.output = a.run/'checkpoint_evaluations'/f'{"-".join(c.stem for c in checkpoints)}-seed{a.seed}'
    if a.run is not None:
        profile = run_profile(a.run)
    else:
        from sc2shop.distillation.environment import load_formal_environment
        profile = load_formal_environment(ROOT, a.environment)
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
    a.output.mkdir(parents=True, exist_ok=True)
    profile.pop('policy_descriptors', None)
    build = a.output/'kernels'
    device = evaluator = descriptors = None
    seeds = np.random.default_rng(a.seed).choice(2**31-1, size=a.episodes, replace=False).tolist()
    cases = [seeds, balanced_heroes(profile, a.episodes), [sum(1 << p for p in default_packs(s)) for s in seeds]]
    atomic_json(a.output/'cases.json', dict(seed=a.seed, cases=cases, profile=profile))
    summary = {}
    for path in checkpoints:
        started = time.perf_counter()
        ck = torch.load(path, map_location='cpu', weights_only=False)
        validate_model_scope(ck['model'], profile)
        encoding = ck['architecture'].get('observation_encoding', 'descriptors')
        if device is None or encoding != device.unit_encoding:
            device = DeviceStorage(a.episodes, build, **device_options(dict(profile, gpu_observation_encoding=encoding)))
            evaluator = FullEvaluator(device, build, profile)
            descriptors = device.tables['policy_descriptors'].clone()
        table = ck['architecture'].get('policy_descriptors')
        device.tables['policy_descriptors'].copy_(
            torch.as_tensor(table, device=device.state.device) if table is not None else descriptors)
        learner = DistillationLearner(student(device, ck['architecture']))
        # A full PPO checkpoint keeps the evaluated JAX parameters under jax_learner.
        learner.restore({'params': ck['jax_learner']['params'] if 'jax_learner' in ck else ck['model']})

        def predict(obs):
            return tuple(torch.utils.dlpack.from_dlpack(x)
                         for x in learner.predict(learner.params, *(jax.dlpack.from_dlpack(t) for t in obs)))
        episodes, timing = evaluator.run(cases, predict)
        result = evaluation_result(episodes, strict=True, suite='full', policy='argmax', card_pool='formal',
            evaluation_role='checkpoint', evaluation_backend='cuda',
            evaluation_scoring_protocol=profile['evaluation_scoring_protocol'],
            live_rules_revision=profile['live_rules_effective']['revision'], checkpoint=str(path))
        atomic_json(a.output/(path.stem+'.json'), result)
        summary[path.stem] = dict(objective=result['statistics']['mean'], final_power=result['rounds']['15']['mean'],
                                  seconds=time.perf_counter()-started, timing=timing, n=len(episodes), checkpoint=str(path))
        atomic_json(a.output/'summary.json', summary)
        print(json.dumps(dict(name=path.stem, **summary[path.stem])), flush=True)
        del predict, learner


if __name__ == '__main__': main()
