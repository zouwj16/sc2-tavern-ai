import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts'))

from sc2shop.launching import gpu, jobs, resume

DEFAULTS = json.loads((ROOT/'configs/launch/defaults.json').read_text('utf8'))


def options(kind, **values):
    base = dict(kind=kind, lane='Z', launch_id='0'*32, gpus=None, cpus=None, root='/tmp/sc2-root')
    return dict(base, **values)


class RequestTest(unittest.TestCase):
    def test_new_stage_copies_full_checkpoint_and_keeps_progress(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);runtime=root/'runtime';(runtime/'configs/training').mkdir(parents=True)
            checkpoint=dict(model={'x':torch.ones(1)},architecture={'kind':'gpu-compact-mlp','width':8},
                optimizer={},jax_learner={},worlds=torch.zeros((2,4)),updates=17,update=17,steps=100,
                torch_rng=torch.zeros(1),cuda_rng=torch.zeros(1),applied_profile={},training_seconds=500)
            torch.save(checkpoint,root/'source.pt')
            gpu.write(runtime/'profile.json',dict(gpu={'batch':2},config={},initial_live_rules={}))
            request=dict(profile='profile.json',initialization=str(root/'source.pt'),continuation=True,
                root=str(root),storage_root='runs',name='hero-swann-specialist-20261027-2',hours=2)
            plan=dict(gpus=[{'uuid':'GPU-0'}],learner_cpus=[0],worker_cpus=[1])
            from sc2shop.native.heroes import NAMES
            with patch.object(gpu,'training_profile',return_value={'hero':NAMES[0]}):path=gpu.prepare_train(runtime,request,plan)
            config=gpu.read(path)
            self.assertEqual(gpu.sha(runtime/'initialization.pt'),gpu.sha(root/'source.pt'))
            self.assertEqual((config['hours'],config['initial_update'],config['initial_steps']),(2,17,100))
            self.assertTrue(config['stage_continuation'])
            self.assertEqual(config['environment']['entropy'],.01)
            self.assertEqual(config['environment']['entropy_final'],.01)

    def test_full_state_new_stage_is_explicit(self):
        request=jobs.make_request(options('train',continuation='/x/latest.pt',hours=2),DEFAULTS)
        self.assertTrue(request['continuation'])
        self.assertEqual(request['initialization'],'/x/latest.pt')
        self.assertEqual(request['hours'],2)

    def test_train_uses_default_profile(self):
        request = jobs.make_request(options('train', initialization='/x/best.pt'), DEFAULTS)
        self.assertEqual(request['profile'], DEFAULTS['profile'])
        self.assertTrue(request['name'].startswith('race-z-finetune-'))
        self.assertEqual(request['hours'], DEFAULTS['hours'])
        profile=gpu.read(ROOT/DEFAULTS['profile'])['config']
        self.assertEqual((profile['entropy'],profile['entropy_final']),(.04,.01))
        self.assertEqual(DEFAULTS['reserved_gpus'],[])
        self.assertEqual(request['max_restarts'], 3)
        self.assertNotIn('evaluation_service_dir',profile)

    def test_recovery_can_be_disabled_but_cannot_exceed_three_attempts(self):
        request = jobs.make_request(options('train', initialization='/x/best.pt', max_restarts=0), DEFAULTS)
        self.assertEqual(request['max_restarts'], 0)
        with self.assertRaises(ValueError):
            jobs.make_request(options('train', initialization='/x/best.pt', max_restarts=4), DEFAULTS)

    def test_obsolete_cross_gpu_profile_is_rejected_before_reading_weights(self):
        with tempfile.TemporaryDirectory() as temp:
            runtime=Path(temp)
            gpu.write(runtime/'bad.json',dict(gpu={'evaluation_gpu':7}))
            with self.assertRaisesRegex(ValueError,'retired'):
                gpu.prepare_train(runtime,{'profile':'bad.json'}, {})

    def test_start_parser_has_gpu_commands_only(self):
        import start
        parser = start.parser()
        for argv in (['train', '--initialization', 'x'], ['distill'],
                     ['status', '--launch-id', '0'*32]):
            self.assertEqual(parser.parse_args(argv).kind, argv[0])
        with self.assertRaises(SystemExit): parser.parse_args(['train', '--initialization', 'x', '--task', 't'])
        with self.assertRaises(SystemExit): parser.parse_args(['train'])
        with self.assertRaises(SystemExit): parser.parse_args(['train', '--initialization', 'a', '--continuation', 'b'])
        self.assertEqual(parser.parse_args(['distill']).distill_config,'configs/training/distill.json')
        with self.assertRaises(SystemExit): parser.parse_args(['distill','--distill-config','alternate.json'])


class CheckpointEvaluationProfileTest(unittest.TestCase):
    def test_published_evaluation_rules_survive_into_the_evaluator(self):
        from sc2shop.native.live_rules import empty_plan
        from scripts import evaluate_checkpoint
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            environment = gpu.training_profile(gpu.read(ROOT/'configs/training/ppo.json'))
            gpu.write(run/'gpu_config.json', dict(environment=environment))
            plan = empty_plan(); plan['revision'] = 1
            plan['permanent'].update(reward_parameters={'kerrigan_queen_bonus': 12345}, unit_values={'HybridGeneral': 3333})
            gpu.write(run/'evaluation_rules.json', plan)
            profile = evaluate_checkpoint.run_profile(run)
            document = profile['live_rules_effective']
            self.assertEqual(document['reward_parameters']['kerrigan_queen_bonus'], 12345)
            self.assertEqual(document['reward_values']['HybridGeneral'], 3333)
            self.assertEqual(document['pool_copies'], {'128': 0})  # AI+13正式卡池保留版本下架项


class ResumeTest(unittest.TestCase):
    def test_resume_refuses_teacher_anchor_before_changing_saved_state(self):
        with tempfile.TemporaryDirectory() as temp:
            root, run, plan = self.make_run(temp)
            old = resume.current_runtime(run)
            config = gpu.read(old/resume.LAUNCH_CONFIG)
            config['environment'] = dict(reference_kl_coef=.3)
            gpu.write(old/resume.LAUNCH_CONFIG, config); gpu.seal(old, 'cuda-jax-ppo')
            before = gpu.sha(run/'latest.pt')
            with self.assertRaisesRegex(ValueError, 'only for explicit'):
                resume.prepare(root, run, plan)
            self.assertEqual(gpu.sha(run/'latest.pt'), before)
            self.assertEqual(list(run.glob('resume-*')), [])
            gpu.write(run/'training_control.json', dict(version=1, revision=1, parameters={'reference_kl_coef':0.}))
            report = resume.prepare(root, run, plan)
            self.assertEqual(gpu.sha(Path(report['checkpoint'])), before)
            self.assertEqual(gpu.read(run/'training_control.json')['parameters']['reference_kl_coef'], 0.)

    def test_fault_capture_requires_support_before_making_a_backup(self):
        with tempfile.TemporaryDirectory() as temp:
            root,run,plan=self.make_run(temp)
            with self.assertRaisesRegex(ValueError,'--current-code'):
                resume.prepare(root,run,plan,fault_capture='sync')
            self.assertEqual(list(run.glob('resume-*')),[])

    def test_fault_capture_is_written_only_to_the_new_runtime(self):
        with tempfile.TemporaryDirectory() as temp:
            root,run,plan=self.make_run(temp)
            old=resume.current_runtime(run)
            (old/'sc2shop/gpu/fault_recorder.py').write_text('# supported')
            gpu.seal(old,'cuda-jax-ppo')
            report=resume.prepare(root,run,plan,fault_capture='sync')
            self.assertEqual(gpu.read(Path(report['runtime'])/resume.LAUNCH_CONFIG)['fault_capture'],'sync')
            self.assertNotIn('fault_capture',gpu.read(old/resume.LAUNCH_CONFIG))
            self.assertEqual(report['fault_capture'],'sync')

    def make_run(self, temp, phase='failed', deadline=None):
        root = Path(temp); old = root/'releases/old'; run = root/'runs/race-z-finetune-20261027'
        (old/'configs/training').mkdir(parents=True); (old/'sc2shop/rl').mkdir(parents=True)
        (old/'sc2shop/rl/training_control.py').write_text('')
        (old/'sc2shop/gpu').mkdir(); (old/'sc2shop/gpu/training_budget.py').write_text('# supports active-time recovery')
        gpu.write(old/resume.LAUNCH_CONFIG, dict(hours=1, learner_gpu='GPU-old'))
        gpu.seal(old, 'cuda-jax-ppo')
        (run/'logs').mkdir(parents=True); torch.save(dict(update=5,training_seconds=1200), run/'latest.pt')
        (run/'eval_results').mkdir(); (run/'final_results').mkdir()
        for update, identifier in ((3, 0), (5, 1), (7, 2)):
            gpu.write(run/f'eval_results/full_u{update:07d}.json', dict(suite_id=f'cuda-rl-{identifier}'))
        gpu.write(run/'final_results/last.json', dict(suite_id='cuda-rl-3'))
        rows = [json.dumps(dict(update=u, loss=float(u))) for u in (3, 4, 5, 6, 7)]
        (run/'metrics.jsonl').write_text('\n'.join(rows)+'\n{"update": 8, "lo')
        gpu.write(run/'launch.json', dict(runtime=str(old)))
        gpu.write(run/'evaluation_status.json', dict(phase='idle'))
        gpu.write(run/'status.json', dict(phase=phase, heartbeat=0, training_seconds=1800,
                                          deadline=deadline if deadline is not None else time.time()+3600))
        plan = dict(gpus=[dict(index=3, uuid='GPU-new')], physical_cores=[[0, 0]], cpus=[1, 2, 3],
                    learner_cpus=[1, 2], worker_cpus=[3])
        return root, run, plan

    def test_failed_run_recomputes_remaining_time_from_checkpoint_and_reseals(self):
        with tempfile.TemporaryDirectory() as temp:
            root, run, plan = self.make_run(temp)
            report = resume.prepare(root, run, plan)
            runtime = Path(report['runtime'])
            config = gpu.read(runtime/resume.LAUNCH_CONFIG)
            self.assertAlmostEqual(config['deadline']-time.time(), 2400, delta=3)
            self.assertEqual(config['resume_total_training_seconds'], 3600)
            self.assertEqual(report['recovery_budget']['checkpoint_training_seconds'],1200)
            self.assertEqual(config['learner_gpu'], 'GPU-new')
            self.assertEqual(torch.load(config['resume_checkpoint'])['update'], 5)
            self.assertEqual(gpu.check_seal(runtime), 'cuda-jax-ppo')
            self.assertFalse((run/'evaluation_status.json').exists())
            self.assertEqual(gpu.read(run/'training_control.json')['parameters']['deadline'], config['deadline'])
            self.assertNotIn('entropy',gpu.read(run/'training_control.json')['parameters'])
            self.assertNotIn('resume_entropy',config)

    def test_rolled_back_records_are_set_aside_and_evaluation_ids_continue(self):
        from sc2shop.gpu.rl_run import next_evaluation_id
        with tempfile.TemporaryDirectory() as temp:
            root, run, plan = self.make_run(temp)
            report = resume.prepare(root, run, plan)
            self.assertEqual([p.name for p in (run/'eval_results').iterdir()], ['full_u0000003.json'])
            self.assertEqual(report['set_aside'], ['metrics.jsonl (3 rows after u5)', 'eval_results/full_u0000005.json',
                                                   'eval_results/full_u0000007.json', 'final_results'])
            kept = [json.loads(line)['update'] for line in (run/'metrics.jsonl').read_text().splitlines()]
            self.assertEqual(kept, [3, 4, 5])
            backup = Path(report['checkpoint']).parent
            self.assertEqual(len((backup/'metrics.jsonl').read_text().splitlines()), 3)
            self.assertEqual(next_evaluation_id(run), 4)
            from sc2shop.rl.evaluation_publication import publish_evaluation
            publish_evaluation(run, dict(suite='full', update=5, steps=50, suite_id='cuda-rl-4', status='complete'))

    def test_completed_but_underspent_run_can_fill_budget_without_entropy_reset(self):
        with tempfile.TemporaryDirectory() as temp:
            root, run, plan = self.make_run(temp, phase='completed', deadline=1)
            report = resume.prepare(root, run, plan)
            config = gpu.read(Path(report['runtime'])/resume.LAUNCH_CONFIG)
            self.assertAlmostEqual(config['deadline']-time.time(),2400,delta=3)
            self.assertEqual(config['hours'],1)
            self.assertNotIn('resume_entropy',config)

    def test_fully_spent_run_needs_hours_and_explicit_extension_keeps_its_behavior(self):
        with tempfile.TemporaryDirectory() as temp:
            root, run, plan = self.make_run(temp, phase='completed')
            torch.save(dict(update=5,training_seconds=3600),run/'latest.pt')
            with self.assertRaises(ValueError): resume.prepare(root, run, plan)
            report = resume.prepare(root, run, plan, hours=2)
            config = gpu.read(Path(report['runtime'])/resume.LAUNCH_CONFIG)
            self.assertAlmostEqual(config['hours'], 2.5)
            self.assertGreater(config['deadline'], time.time()+7000)
            self.assertEqual(config['resume_entropy'],.01)
            self.assertEqual(gpu.read(run/'training_control.json')['parameters']['entropy'],.01)

    def test_fault_recovery_restores_exact_deadline_without_resetting_entropy_or_budget(self):
        with tempfile.TemporaryDirectory() as temp:
            root, run, plan = self.make_run(temp, phase='completed')
            deadline = time.time()+10000
            report = resume.prepare(root, run, plan, deadline=deadline)
            config = gpu.read(Path(report['runtime'])/resume.LAUNCH_CONFIG)
            self.assertEqual(config['deadline'], deadline)
            self.assertEqual(config['hours'], 1)
            self.assertNotIn('resume_entropy',config)
            self.assertNotIn('entropy',gpu.read(run/'training_control.json')['parameters'])
            with self.assertRaises(ValueError):resume.deadline_for(run,hours=2,deadline=deadline)

    def test_fixed_update_fault_recovery_preserves_budget_and_no_deadline(self):
        with tempfile.TemporaryDirectory() as temp:
            root, run, plan = self.make_run(temp)
            runtime = resume.current_runtime(run)
            config = gpu.read(runtime/resume.LAUNCH_CONFIG); config['max_updates'] = 768
            gpu.write(runtime/resume.LAUNCH_CONFIG, config); gpu.seal(runtime, 'cuda-jax-ppo')
            status = gpu.read(run/'status.json'); status.update(deadline=None, budget_mode='updates')
            gpu.write(run/'status.json', status)
            report = resume.prepare(root, run, plan)
            config = gpu.read(Path(report['runtime'])/resume.LAUNCH_CONFIG)
            self.assertIsNone(report['deadline'])
            self.assertIsNone(config['deadline'])
            self.assertEqual(config['max_updates'], 768)
            self.assertFalse((run/'training_control.json').exists())

    def test_live_run_is_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            root, run, plan = self.make_run(temp, phase='training')
            status = gpu.read(run/'status.json'); status['heartbeat'] = time.time(); gpu.write(run/'status.json', status)
            with self.assertRaises(ValueError): resume.prepare(root, run, plan)

    def test_crashed_learner_with_fresh_heartbeat_is_resumable(self):
        import os, socket, subprocess
        with tempfile.TemporaryDirectory() as temp:
            root, run, plan = self.make_run(temp, phase='training')
            dead = subprocess.Popen([sys.executable, '-c', 'pass']); dead.wait()
            status = gpu.read(run/'status.json')
            status.update(heartbeat=time.time(), pid=os.getpid(), host=socket.gethostname()); gpu.write(run/'status.json', status)
            self.assertTrue(resume.alive(run))
            status['pid'] = dead.pid; gpu.write(run/'status.json', status)
            self.assertFalse(resume.alive(run))
            self.assertAlmostEqual(resume.prepare(root, run, plan)['deadline']-time.time(),2400,delta=3)


if __name__ == '__main__':
    unittest.main()
