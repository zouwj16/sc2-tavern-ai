"""Synchronous PPO evaluation directly from the learner's resident GPU parameters."""
import json
import os
from pathlib import Path
import time


class ResidentEvaluator:
    def __init__(self, folder, root, config, learner, first_id=0):
        import torch
        import jax
        from .runtime import DeviceStorage
        from .evaluation import FullEvaluator, device_options
        from sc2shop.rl.evaluation_scoring import evaluation_profile
        self.folder, self.config, self.learner = Path(folder), config, learner
        self.request_id = first_id - 1
        self.profile = evaluation_profile(config['environment'], self.folder)
        self.build = Path(root) / 'cache' / self.folder.name / 'kernels'
        self.device = DeviceStorage(config['evaluation_episodes'], self.build, **device_options(self.profile))
        self.full = FullEvaluator(self.device, self.build, self.profile)
        self.best, self.best_params, self.best_metadata = float('-inf'), learner.params, None
        best_file = self.folder / 'best.pt'
        best_info = self.folder / 'best.json'
        if best_file.exists() and best_info.exists():
            saved = json.loads(best_info.read_text())
            if saved.get('scoring_revision') == self.profile['live_rules_effective']['revision']:
                # Import a persisted best once at recovery; evaluation itself has no disk/host weight hop.
                checkpoint = torch.load(best_file, map_location=self.device.state.device, weights_only=False)
                self.best_params = {k: jax.dlpack.from_dlpack(v) for k, v in checkpoint.pop('model').items()}
                self.best_metadata, self.best = checkpoint, saved['objective']

    def evaluate(self, params, metadata, role='development', label=''):
        import torch
        import jax
        from sc2shop.rl.monitoring import atomic_json
        from sc2shop.rl.evaluation_scoring import evaluation_profile
        from sc2shop.rl.evaluation_metrics import evaluation_result
        from sc2shop.rl.evaluation_publication import publish_evaluation
        from sc2shop.native.rules import default_packs
        from .hero_scope import balanced_heroes
        from .evaluation import FullEvaluator
        from .evaluation_storage import compact_history
        updated = evaluation_profile(self.config['environment'], self.folder)
        if updated['live_rules_effective']['revision'] != self.profile['live_rules_effective']['revision']:
            self.device.apply_rules(updated, self.profile)
            self.profile = updated
            self.full = FullEvaluator(self.device, self.build, self.profile)
            self.best = float('-inf')
        self.request_id += 1
        n = self.device.batch
        seeds = list(range(self.config['seed'] * 100000 + self.request_id*n,
                           self.config['seed'] * 100000 + (self.request_id+1)*n))
        cases = [seeds, balanced_heroes(self.profile, n),
                 [sum(1 << p for p in default_packs(s)) for s in seeds]]
        resources = dict(shared_training_gpu=self.config['learner_gpu'],
                         pid=os.getpid(), parameter_transport='resident-gpu', execution='in-process')
        atomic_json(self.folder/'evaluation_status.json', dict(phase='evaluating', request_id=self.request_id,
            update=metadata['update'], pid=os.getpid(), resources=resources))
        atomic_json(self.folder/'evaluation_rules_status.json', dict(
            revision=self.profile['live_rules_effective']['revision'],
            plan_revision=self.profile.get('evaluation_plan_revision', 0),
            effective=self.profile['live_rules_effective'], request_id=self.request_id,
            applied_at=time.time(), protocol=self.profile['evaluation_scoring_protocol']))
        def predict(obs):
            values = self.learner.predict(params, *(jax.dlpack.from_dlpack(x) for x in obs))
            return tuple(torch.utils.dlpack.from_dlpack(x) for x in values)
        started = time.perf_counter()
        self.full.fault_recorder=getattr(self,'fault_recorder',None)
        if self.full.fault_recorder:
            self.full.fault_checkpoint=dict(metadata,updates=metadata['update'],applied_profile=self.profile,
                replay_kind='evaluation',evaluation_request_id=self.request_id,
                model={k:torch.utils.dlpack.from_dlpack(v) for k,v in params.items()})
        episodes, timing = self.full.run_device(cases, predict)
        result = evaluation_result(episodes, strict=True, suite='full', suite_id=f'cuda-rl-{self.request_id}',
            **{k:metadata[k] for k in ('update', 'steps', 'training_seconds')}, seconds=metadata['training_seconds'],
            policy='argmax', card_pool='formal', evaluation_backend='cuda', evaluation_role=role,
            completed_at=time.time(), evaluation_seconds=timing, evaluation_gpu=self.config['learner_gpu'],
            evaluation_execution='resident-in-process', evaluation_scoring_protocol=self.profile['evaluation_scoring_protocol'],
            live_rules_revision=self.profile['live_rules_effective']['revision'])
        improved = False
        if role == 'final':
            atomic_json(self.folder/'final_results'/(label+'.json'), result)
        else:
            publish_evaluation(self.folder, result)
            compact_history(self.folder)
            if result['statistics']['mean'] > self.best:
                self.best = result['statistics']['mean']
                self.best_params, self.best_metadata = params, dict(metadata)
                improved = True
                atomic_json(self.folder/'best.json', dict(objective=self.best, evaluation_id=self.request_id,
                    scoring_revision=self.profile['live_rules_effective']['revision'], **metadata))
        atomic_json(self.folder/'evaluation_status.json', dict(phase='idle', request_id=self.request_id,
            update=metadata['update'], objective=result['statistics']['mean'], seconds=time.perf_counter()-started,
            pid=os.getpid(), resources=resources))
        return improved
