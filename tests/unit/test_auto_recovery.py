import copy
from contextlib import nullcontext
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from sc2shop.launching import auto_recovery as ar
from sc2shop.launching.gpu import read, write


class RecoveryDecisionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.run = self.root/'run'; self.run.mkdir()
        (self.run/'auto_recovery').mkdir(); (self.run/'logs').mkdir()
        (self.run/'latest.pt').write_bytes(b'full checkpoint sentinel')
        self.status = dict(phase='failed', pid=123, update=299, deadline=time.time()+3600,
                           error='CUDA_ERROR_ILLEGAL_ADDRESS')
        write(self.run/'status.json', self.status)
        self.state = dict(root=str(self.root), run=str(self.run), source=str(self.root),
            kind='cuda-jax-ppo', attempts_used=0, max_restarts=3,
            target=dict(runtime='original', learner=None, launcher=None))
        self.lock = patch.object(ar, 'operation_lock', lambda *a, **k: nullcontext())
        self.lock.start(); self.addCleanup(self.lock.stop)
        self.budget = patch('sc2shop.launching.resume.recovery_budget', return_value=dict(remaining_seconds=2400,total_seconds=3600))
        self.budget.start(); self.addCleanup(self.budget.stop)

    def dispatch(self, run, state, deadline):
        runtime = 'retry-%d' % state['attempts_used']
        write(run/'resume_dispatch.json', dict(runtime=runtime, learner=None, launcher=None))
        return dict(runtime=runtime, checkpoint='backup/resume.pt', deadline=deadline,
                    checkpoint_sha256='test-sha')

    def test_three_attempt_cap_survives_watcher_state_reload_and_saves_last_failure(self):
        with patch.object(ar, 'recover', side_effect=self.dispatch) as recover:
            for number in range(1, 4):
                self.assertTrue(ar.tick(self.run, self.state))
                self.assertEqual(self.state['attempts_used'], number)
                # Simulate a watcher restart: reload only the durable receipt.
                write(self.run/'auto_recovery/status.json', self.state)
                self.state = read(self.run/'auto_recovery/status.json')
            self.assertFalse(ar.tick(self.run, self.state))
        self.assertEqual(recover.call_count, 3)
        self.assertEqual(self.state['reason'], 'attempt_limit')
        self.assertEqual(len(list((self.run/'auto_recovery').glob('attempt-*.json'))), 3)
        last = read(self.run/'auto_recovery/attempt-03.json')
        self.assertEqual(last['outcome'], 'runtime_failed')
        self.assertEqual(read(self.run/'auto_recovery/terminal_failure.json')['status']['error'], self.status['error'])

    def test_no_restart_for_completion_pause_stop_or_missing_full_state(self):
        for status in [dict(phase='completed'), dict(phase='paused'), dict(user_requested_stop=True)]:
            with self.subTest(status=status), patch.object(ar, 'recover') as recover:
                write(self.run/'status.json', dict(self.status, **status))
                self.assertFalse(ar.tick(self.run, copy.deepcopy(self.state)))
                recover.assert_not_called()
        write(self.run/'status.json', self.status); (self.run/'latest.pt').unlink()
        self.assertFalse(ar.tick(self.run, self.state))
        self.assertEqual(self.state['reason'], 'no_full_checkpoint')

    def test_failed_but_live_child_or_launcher_is_never_restarted(self):
        for member in ['learner', 'launcher']:
            state = copy.deepcopy(self.state)
            state['target'][member] = dict(pid=123, created=1)
            with patch.object(ar, 'running', side_effect=bool), patch.object(ar, 'recover') as recover:
                self.assertTrue(ar.tick(self.run, state))
                self.assertEqual(state['attempts_used'], 0)
                recover.assert_not_called()

    def test_pid_reuse_does_not_count_as_the_same_live_process(self):
        with patch.object(ar, 'process_ref', return_value=dict(pid=5, created=2)):
            self.assertFalse(ar.running(dict(pid=5, created=1)))

    def test_failure_evidence_links_only_this_learners_cuda_capture(self):
        folder=self.run/'cuda_faults';folder.mkdir()
        write(folder/'latest.json',dict(pid=123,checkpoint='boundary.pt',root_cause='unconfirmed'))
        evidence=ar.failure_evidence(self.run,self.state,self.status)
        self.assertEqual(evidence['cuda_fault_capture']['checkpoint'],'boundary.pt')
        write(folder/'latest.json',dict(pid=124,checkpoint='old.pt'))
        self.assertNotIn('cuda_fault_capture',ar.failure_evidence(self.run,self.state,self.status))

    def test_launch_failures_count_toward_limit_and_back_off(self):
        with patch.object(ar, 'recover', side_effect=ValueError('No idle GPU')) as recover:
            self.assertTrue(ar.tick(self.run, self.state))
            self.assertTrue(ar.tick(self.run, self.state))
            self.assertEqual(recover.call_count, 1)
        attempt = read(self.run/'auto_recovery/attempt-01.json')
        self.assertEqual(attempt['outcome'], 'launch_failed')
        self.assertIn('No idle GPU', attempt['error'])

    def test_manual_resume_lock_prevents_duplicate_dispatch_without_consuming_attempt(self):
        with patch.object(ar, 'operation_lock', side_effect=BlockingIOError), patch.object(ar, 'recover') as recover:
            self.assertTrue(ar.tick(self.run, self.state))
            self.assertEqual(self.state['attempts_used'], 0)
            recover.assert_not_called()

    def test_remaining_budget_replaces_deadline_without_resetting_other_controls(self):
        deadline = time.time()+90
        write(self.run/'training_control.json', dict(parameters=dict(deadline=deadline, entropy=.023)))
        with patch.object(ar, 'recover', side_effect=self.dispatch) as recover:
            ar.tick(self.run, self.state)
        self.assertAlmostEqual(recover.call_args.args[2]-time.time(),2400,delta=1)
        self.assertEqual(read(self.run/'training_control.json')['parameters']['entropy'], .023)

    def test_explicit_stop_marker_prevents_recovery_even_before_deadline_applies(self):
        write(self.run/'auto_recovery/user_stop.json', dict(requested_at=time.time()))
        with patch.object(ar, 'recover') as recover:
            self.assertFalse(ar.tick(self.run, self.state))
            recover.assert_not_called()
        self.assertEqual(self.state['reason'], 'user_stop')

    def test_fixed_update_budget_does_not_gain_a_new_wall_clock_deadline(self):
        write(self.run/'status.json', dict(self.status, deadline=None, budget_mode='updates', target_updates=768))
        with patch.object(ar, 'recover', side_effect=self.dispatch) as recover:
            ar.tick(self.run, self.state)
        self.assertIsNone(recover.call_args.args[2])

    def test_abrupt_exit_is_recorded_as_failure_instead_of_staying_training(self):
        write(self.run/'status.json', dict(self.status, phase='training'))
        with patch.object(ar, 'recover', side_effect=self.dispatch): ar.tick(self.run, self.state)
        status = read(self.run/'status.json')
        self.assertEqual(status['phase'], 'failed')
        self.assertEqual(status['detected_by'], 'auto_recovery')

    def test_failed_resume_startup_does_not_inherit_previous_completed_status(self):
        self.state['target']['started_at'] = time.time()
        write(self.run/'status.json', dict(self.status, phase='completed', heartbeat=0))
        with patch.object(ar, 'recover', side_effect=self.dispatch) as recover:
            self.assertTrue(ar.tick(self.run, self.state))
        recover.assert_called_once()

    def test_recover_uses_full_state_path_without_hours_migration_or_current_code(self):
        from sc2shop.launching import jobs, resume
        (self.root/'configs/launch').mkdir(parents=True)
        write(self.root/'configs/launch/defaults.json', dict(reserved_gpus=[], minimum_gpu_memory_mb=8192,
            minimum_available_ram_gb=dict(train=16), minimum_free_disk_gb=16))
        plan = dict(gpus=[dict(uuid='GPU-new')])
        with patch.object(jobs, 'resource_plan', return_value=plan), \
             patch.object(resume, 'prepare', return_value={'report': 1}) as prepare, \
             patch.object(resume, 'start') as start:
            ar.recover(self.run, self.state, self.status['deadline'])
        self.assertEqual(prepare.call_args.args, (str(self.root), self.run, plan))
        self.assertEqual(prepare.call_args.kwargs, {})
        start.assert_called_once()

    def test_failed_device_history_survives_reload_and_is_passed_to_resource_selection(self):
        from sc2shop.launching import jobs, resume
        (self.root/'configs/launch').mkdir(parents=True)
        write(self.root/'configs/launch/defaults.json', dict(reserved_gpus=[], minimum_gpu_memory_mb=8192,
            minimum_available_ram_gb=dict(train=16), minimum_free_disk_gb=16))
        for index in (2, 4):
            runtime=self.root/f'runtime-{index}';config=runtime/'configs/training/launch-gpu-rl.json'
            config.parent.mkdir(parents=True);write(config,dict(learner_gpu=f'GPU-{index}'))
            self.state['target']['runtime']=str(runtime)
            with patch.object(jobs,'resource_plan',return_value=dict(gpus=[dict(uuid='GPU-5')])) as select, \
                 patch.object(resume,'prepare',return_value={}),patch.object(resume,'start'):
                ar.recover(self.run,self.state,self.status['deadline'])
            self.assertIn(f'GPU-{index}',select.call_args.args[0]['deprioritized_gpu_uuids'])
            self.state=read(self.run/'auto_recovery/status.json')
        self.assertEqual(self.state['failed_gpu_uuids'],['GPU-2','GPU-4'])
        self.assertEqual(self.state['attempts_used'],0)  # selection does not reset or consume the counter
        events=[json.loads(row) for row in (self.run/'auto_recovery/events.jsonl').read_text().splitlines()]
        self.assertEqual(events[-1]['selected_gpu_uuids'],['GPU-5'])
        self.assertFalse(events[-1]['reused_failed_gpu'])

    def test_expired_old_deadline_still_recovers_unspent_saved_budget(self):
        write(self.run/'status.json',dict(self.status,deadline=1))
        with patch.object(ar,'recover',side_effect=self.dispatch) as recover:
            self.assertTrue(ar.tick(self.run,self.state))
        self.assertAlmostEqual(recover.call_args.args[2]-time.time(),2400,delta=1)

    def test_saved_budget_exhaustion_stops_without_using_a_retry(self):
        with patch('sc2shop.launching.resume.recovery_budget',return_value=dict(remaining_seconds=0)),patch.object(ar,'recover') as recover:
            self.assertFalse(ar.tick(self.run,self.state))
        recover.assert_not_called()
        self.assertEqual(self.state['attempts_used'],0)
        self.assertEqual(self.state['reason'],'training_budget_exhausted')

    def test_recovered_progress_and_verification_are_recorded(self):
        with patch.object(ar, 'recover', side_effect=self.dispatch): ar.tick(self.run, self.state)
        self.state['target']['learner'] = dict(pid=42, created=1)
        write(self.run/'status.json', dict(self.status, phase='training', pid=42, update=308))
        write(self.run/'resume_verification.json', dict(parameters_and_adam_equal=True, worlds_equal=True))
        with patch.object(ar, 'running', side_effect=bool): ar.tick(self.run, self.state)
        attempt = read(self.run/'auto_recovery/attempt-01.json')
        self.assertEqual(attempt['outcome'], 'progressing')
        self.assertEqual(attempt['status']['update'], 308)
        self.assertTrue(attempt['resume_verification']['worlds_equal'])


@unittest.skipIf(os.name == 'nt', 'Linux process and flock integration')
class RecoveryProcessTest(unittest.TestCase):
    setUp = RecoveryDecisionTest.setUp
    def test_real_process_exits_trigger_only_three_replacements(self):
        children = []
        def crash(run, state, deadline):
            script = "import json,sys,time;time.sleep(.03);json.dump(dict(phase='failed',pid=__import__('os').getpid(),update=300,deadline=float(sys.argv[2]),error='injected exit'),open(sys.argv[1],'w'));sys.exit(1)"
            child = subprocess.Popen([sys.executable, '-c', script, str(run/'status.json'), str(deadline)])
            children.append(child)
            target = dict(runtime='retry-%d' % state['attempts_used'], learner=ar.process_ref(child.pid), launcher=None)
            write(run/'resume_dispatch.json', target)
            return dict(runtime=target['runtime'], deadline=deadline)
        with patch.object(ar, 'recover', side_effect=crash):
            for _ in range(3):
                self.assertTrue(ar.tick(self.run, self.state))
                children[-1].wait(timeout=5)
            self.assertFalse(ar.tick(self.run, self.state))
        self.assertEqual(len(children), 3)
        self.assertEqual(self.state['reason'], 'attempt_limit')

    def test_real_exclusive_lock_refuses_a_second_owner(self):
        self.lock.stop()
        with ar.operation_lock(self.run):
            code = 'from sc2shop.launching.auto_recovery import operation_lock;from pathlib import Path;import sys\nwith operation_lock(Path(sys.argv[1])): pass'
            result = subprocess.run([sys.executable, '-c', code, str(self.run)], capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b'BlockingIOError', result.stderr)

    def test_detached_watcher_attach_is_idempotent_and_does_not_reset_count(self):
        self.lock.stop()
        runtime = self.root/'runtime'; runtime.mkdir()
        write(runtime/'RUNTIME.json', dict(kind='cuda-jax-ppo'))
        write(self.run/'launch.json', dict(runtime=str(runtime)))
        script = "import time,json,sys,os;time.sleep(1);json.dump(dict(phase='completed',pid=os.getpid(),update=5,heartbeat=time.time()),open(sys.argv[1],'w'))"
        child = subprocess.Popen([sys.executable, '-c', script, str(self.run/'status.json')])
        self.addCleanup(lambda: child.poll() is None and child.kill())
        write(self.run/'status.json', dict(self.status, phase='completed', pid=123, heartbeat=0))
        write(self.run/'resume_dispatch.json',dict(runtime=str(runtime),learner=ar.process_ref(child.pid),launcher=None,started_at=time.time()))
        write(self.run/'auto_recovery/status.json', dict(attempts_used=2))
        source = Path(__file__).resolve().parents[2]
        first = ar.schedule(source, self.root, self.run)
        second = ar.schedule(source, self.root, self.run)
        self.assertEqual(first['watcher'], second['watcher'])
        self.assertEqual(first['attempts_used'], 2)
        child.wait(timeout=5)
        limit = time.time()+10
        while time.time()<limit:
            result = read(self.run/'auto_recovery/status.json')
            if result['phase'] == 'finished': break
            time.sleep(.05)
        self.assertEqual(result['reason'], 'completed')
        self.assertEqual(result['attempts_used'], 2)


if __name__ == '__main__': unittest.main()
