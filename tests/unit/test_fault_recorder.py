import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from sc2shop.gpu.fault_recorder import FaultRecorder


class FaultRecorderTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.folder=Path(self.temp.name)

    def test_fault_can_save_last_good_state_when_cuda_api_is_unusable(self):
        recorder=FaultRecorder(self.folder)
        original=torch.arange(8)
        recorder.begin(17,entropy=.031)
        recorder.capture(dict(worlds=original,updates=17,jax_learner={'m':torch.ones(2)}))
        original.zero_()
        recorder.record_rollout(torch.ones((2,3),dtype=torch.int64))
        recorder.record_order(torch.tensor([[2,0,1]]))
        recorder.learning(reference_kl_coef=0.)
        try:
            with recorder.operation('policy.predict',rollout_step=2):raise RuntimeError('CUDA_ERROR_ILLEGAL_ADDRESS')
        except RuntimeError as error:
            # Any attempt to read or synchronize the poisoned device is a bug.
            with (patch('torch.cuda.synchronize',side_effect=AssertionError('poisoned GPU')),
                  patch('torch.cuda.get_rng_state',side_effect=AssertionError('poisoned GPU'))):
                report=recorder.fail(error)
        saved=torch.load(report['checkpoint'],weights_only=False)
        torch.testing.assert_close(saved['worlds'],torch.arange(8))
        torch.testing.assert_close(saved['fault_replay']['optimizer_order'],torch.tensor([[2,0,1]]))
        self.assertEqual(report['root_cause'],'unconfirmed')
        self.assertEqual(report['boundary_update'],17)
        self.assertEqual(report['operation'],'policy.predict')
        self.assertEqual(report['action_prefix'],2)
        self.assertEqual(report['last_synchronized']['operation'],'boundary_snapshot')

    def test_failed_next_capture_preserves_previous_published_boundary(self):
        recorder=FaultRecorder(self.folder)
        recorder.begin(10);recorder.capture(dict(worlds=torch.tensor([10]),updates=10))
        recorder.begin(11)
        with patch('sc2shop.gpu.checkpoint_writer._cpu_snapshot',side_effect=RuntimeError('copy failed')):
            with self.assertRaises(RuntimeError):recorder.capture(dict(worlds=torch.tensor([11]),updates=11))
        report=recorder.fail(RuntimeError('copy failed'))
        saved=torch.load(report['checkpoint'],weights_only=False)
        self.assertEqual(saved['updates'],10)
        self.assertEqual(report['context']['update'],11)
        self.assertEqual(report['action_prefix'],0)

    def test_sync_mode_preserves_failing_action_without_claiming_root_cause(self):
        recorder=FaultRecorder(self.folder,'sync')
        recorder.begin(1);recorder.capture(dict(worlds=torch.tensor([0]),updates=1))
        action=torch.tensor([4,7])
        with patch('torch.cuda.synchronize'):
            with recorder.operation('action.sample',rollout_step=0):pass
            recorder.record_action(action,0,3)
            try:
                with recorder.operation('env.advance',rollout_step=0):raise RuntimeError('illegal access')
            except RuntimeError as error:report=recorder.fail(error)
        action.zero_()
        saved=torch.load(report['checkpoint'],weights_only=False)
        torch.testing.assert_close(saved['fault_replay']['actions'],torch.tensor([[4,7]]))
        self.assertEqual(report['operation'],'env.advance')
        self.assertEqual(report['last_synchronized']['operation'],'action.sample')
        self.assertTrue(report['synchronization_enabled'])
        self.assertEqual(report['root_cause'],'unconfirmed')

    def test_metadata_mode_does_not_copy_state_or_synchronize(self):
        recorder=FaultRecorder(self.folder,'metadata')
        with (patch('sc2shop.gpu.checkpoint_writer._cpu_snapshot',side_effect=AssertionError('no copy')),
              patch('torch.cuda.synchronize',side_effect=AssertionError('no extra barrier'))):
            recorder.begin(1)
            with recorder.operation('policy.predict'):recorder.capture({})
            report=recorder.fail(RuntimeError('failed'))
        self.assertIsNone(report['checkpoint'])
        self.assertFalse(report['synchronization_enabled'])

    def test_retention_only_removes_own_old_incidents_and_keeps_normal_checkpoints(self):
        (self.folder/'latest.pt').write_bytes(b'ordinary checkpoint')
        recorder=FaultRecorder(self.folder)
        for i in range(6):
            recorder.begin(i);recorder.capture(dict(worlds=torch.tensor([i]),updates=i))
            recorder.fail(RuntimeError(str(i)))
        self.assertEqual(len(list(recorder.folder.glob('incident-*'))),4)
        self.assertEqual((self.folder/'latest.pt').read_bytes(),b'ordinary checkpoint')
        self.assertEqual(json.loads((recorder.folder/'latest.json').read_text())['boundary_update'],5)
        recorder.close();self.assertIsNone(recorder.boundary)

    def test_invalid_mode_is_rejected(self):
        with self.assertRaises(ValueError):FaultRecorder(self.folder,'typo')

    def test_evaluation_failure_keeps_its_own_boundary_and_action_prefix(self):
        import ctypes as C
        from types import SimpleNamespace
        from sc2shop.gpu.evaluation import FullEvaluator
        recorder=FaultRecorder(self.folder,'sync')
        device=SimpleNamespace(state=torch.zeros((2,4),dtype=torch.uint8),batch=2,
            arguments=C.c_int(),rules=C.c_int(),rewards=torch.zeros(2),dones=torch.zeros(2,dtype=torch.bool),metrics=torch.zeros(2))
        device.reset=lambda *args:None
        device.observe=lambda:()
        device.stream=lambda:0
        def advance(*args):device.state.add_(1)
        device.library=SimpleNamespace(evaluate_metrics_step_batch=advance)
        evaluator=FullEvaluator.__new__(FullEvaluator)
        evaluator.device=device;evaluator.reports=torch.zeros((2,15,56));evaluator.race_values=torch.zeros(1)
        evaluator.fault_recorder=recorder
        evaluator.fault_checkpoint=dict(updates=9,evaluation_request_id=3,replay_kind='evaluation')
        calls=0
        def predict(observation):
            nonlocal calls
            calls+=1
            if calls==18:raise RuntimeError('evaluation failure')
            return torch.tensor([[0.,1.],[0.,1.]]),None
        with patch('torch.cuda.synchronize'):
            try:evaluator.run_device(([1,2],[52,52],[2,2]),predict)
            except RuntimeError as error:report=recorder.fail(error)
        saved=torch.load(report['checkpoint'],weights_only=False)
        self.assertEqual(report['operation'],'evaluation.policy.predict')
        self.assertEqual(saved['replay_kind'],'evaluation')
        torch.testing.assert_close(saved['worlds'],torch.full((2,4),16,dtype=torch.uint8))
        torch.testing.assert_close(saved['fault_replay']['actions'],torch.ones((1,2),dtype=torch.int64))

    def test_sync_launch_requests_lineinfo_without_globally_blocking_cuda(self):
        from sc2shop.launching.gpu import jax_environment
        normal=jax_environment(self.folder,self.folder,{'fault_capture':'boundary'},base={})
        debug=jax_environment(self.folder,self.folder,{'fault_capture':'sync'},base={})
        self.assertNotIn('SC2_GPU_LINEINFO',normal)
        self.assertEqual(debug['SC2_GPU_LINEINFO'],'1')
        self.assertNotIn('CUDA_LAUNCH_BLOCKING',debug)


if __name__=='__main__':unittest.main()
