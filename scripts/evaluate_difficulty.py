"""Paired full CUDA evaluations of deployed difficulty levels 1..5."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--run', type=Path, help='source student run supplies evaluation rules')
    p.add_argument('--environment', default='configs/training/distill_environment.json',
                   help='repository-relative environment config, used when --run is omitted')
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--sha256', help='expected checkpoint SHA-256 (checked when given)')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--episodes', type=int, help='Default: every supported hero, 64 games each')
    p.add_argument('--gpu',type=int,help='idle GPU index, exclusively leased for this evaluation; default selects one')
    p.add_argument('--seed', type=int, default=20261029)
    p.add_argument('--levels', type=int, nargs='+', default=list(range(1, 6)))
    p.add_argument('--settings', type=Path, default=Path('configs/deployment/difficulty_settings.json'),
                   help='sampler settings installed in the released map (repository-relative or absolute)')
    p.add_argument('--recipes', type=Path, help='named sampler settings for calibration; overrides --settings')
    a = p.parse_args()
    if a.episodes is None:
        from sc2shop.native.heroes import SUPPORTED_NAMES as NAMES
        a.episodes=len(NAMES)*64
    if a.recipes and not a.recipes.is_absolute():
        a.recipes = Path(__file__).resolve().parents[1] / a.recipes
    if not a.settings.is_absolute():
        a.settings = Path(__file__).resolve().parents[1] / a.settings
    recipes = json.loads(a.recipes.read_text('utf8')) if a.recipes else {'': json.loads(a.settings.read_text('utf8'))}
    digest = hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    if a.sha256 and digest != a.sha256:
        raise ValueError('Checkpoint differs from the deployed student')
    from sc2shop.launching.resources import inspect_host, reserve, choose
    plan = choose(inspect_host(lock_root=a.root),'train',None if a.gpu is None else [a.gpu])
    with reserve(a.root, plan):
        os.environ['CUDA_VISIBLE_DEVICES'] = plan['gpus'][0]['uuid']
        os.sched_setaffinity(0, set(plan['learner_cpus']))
        import torch
        import jax
        import numpy as np
        torch.set_num_threads(1)
        from scripts.evaluate_checkpoint import run_profile
        from sc2shop.gpu.runtime import DeviceStorage
        from sc2shop.gpu.evaluation import FullEvaluator, device_options
        from sc2shop.gpu.distillation import student, DistillationLearner
        from sc2shop.gpu.difficulty import DifficultySampler
        from sc2shop.gpu.hero_scope import balanced_heroes
        from sc2shop.native.rules import default_packs
        from sc2shop.rl.evaluation_metrics import evaluation_result
        from sc2shop.rl.monitoring import atomic_json
        if a.run is not None:
            profile = run_profile(a.run)
        else:
            from sc2shop.distillation.environment import load_formal_environment
            profile = load_formal_environment(Path(__file__).resolve().parents[1], a.environment)
        checkpoint = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
        profile['gpu_observation_encoding'] = checkpoint['architecture']['observation_encoding']
        profile.pop('policy_descriptors', None)
        a.output.mkdir(parents=True, exist_ok=False)
        build = a.output / 'kernels'
        device = DeviceStorage(a.episodes, build, **device_options(profile))
        evaluator = FullEvaluator(device, build, profile)
        learner = DistillationLearner(student(device, checkpoint['architecture']))
        learner.restore({'params': checkpoint['model']})
        seeds = np.random.default_rng(a.seed).choice(2**31-1, a.episodes, replace=False).tolist()
        cases = [seeds, balanced_heroes(profile, a.episodes),
                 [sum(1 << p for p in default_packs(s)) for s in seeds]]
        case_hash = hashlib.sha256(json.dumps(cases).encode()).hexdigest()
        atomic_json(a.output / 'cases.json', dict(cases=cases, case_hash=case_hash, profile=profile))
        world = device.state.view(torch.int32)
        round_column = evaluator.inspector.layout['World']['round'] // 4
        done_column = evaluator.inspector.layout['World']['done'] // 4
        summary = dict(checkpoint=str(a.checkpoint), checkpoint_sha256=digest,
                       episodes=a.episodes, seed=a.seed, case_hash=case_hash, resources=plan,
                       policy='map-difficulty sampler; level5 argmax',
                       precision='float GPU inference and sampling; not Galaxy fixed-point engine', levels={})
        jobs = [(name, level, settings) for name, settings in recipes.items() for level in a.levels]
        for name, level, settings in jobs:
            label = f'{name}-level-{level}' if name else f'level-{level}'
            sampler = DifficultySampler(a.episodes, level, device.state.device, **settings)
            def predict(obs):
                outputs = learner.predict(learner.params, *(jax.dlpack.from_dlpack(x) for x in obs))
                logits, value = (torch.utils.dlpack.from_dlpack(x) for x in outputs)
                action = sampler.select(logits, obs[3], world[:, round_column], world[:, done_column] != 0)
                # Reuse FullEvaluator's execution and measurement path unchanged.
                selected = torch.zeros_like(logits).scatter_(1, action[:, None], 1)
                return selected, value
            episodes, timing = evaluator.run(cases, predict)
            result = evaluation_result(episodes, strict=True, suite='full', suite_id=case_hash,
                policy='argmax' if level == 5 else 'map-difficulty-'+str(level), card_pool='formal',
                evaluation_backend='cuda', evaluation_role='difficulty-curve',
                evaluation_scoring_protocol=profile['evaluation_scoring_protocol'],
                live_rules_revision=profile['live_rules_effective']['revision'])
            atomic_json(a.output / f'{label}.json', result)
            objective = np.array([e['objective'] for e in episodes])
            final = np.array([e['rounds'][15] for e in episodes])
            row = dict(objective=float(objective.mean()), final_power=float(final.mean()),
                       objective_se=float(objective.std(ddof=1)/np.sqrt(a.episodes)),
                       final_power_se=float(final.std(ddof=1)/np.sqrt(a.episodes)),
                       changes_per_game=float(sampler.total_changes.float().mean().item()),
                       draws_per_game=float(sampler.total_draws.float().mean().item()), timing=timing)
            row['settings'] = settings
            summary['levels'][label if name else str(level)] = row
            atomic_json(a.output / 'summary.json', summary)
            print(json.dumps(dict(label=label, level=level, **row)), flush=True)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
