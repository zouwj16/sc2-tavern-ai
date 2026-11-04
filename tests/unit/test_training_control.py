import copy
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest

from sc2shop.rl.monitoring import atomic_json
from sc2shop.rl.training_control import (DeadlineControl, PlanReader, TrainingControl, normalize, restore_config,
                                         supported_keys)


class TrainingControlTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.run = Path(self.directory.name)
        self.config = dict(lr=5e-5, entropy=.02, save_every=5, eval_every=10, eval_full_every=25, hours=2)
        self.optimizer = SimpleNamespace(param_groups=[dict(lr=5e-5)], state={'moment':object()})

    def publish(self, revision=1, **parameters):
        atomic_json(self.run/'training_control.json',dict(version=1,revision=revision,parameters=parameters))

    def test_actual_parameters_change_without_resetting_optimizer_moments(self):
        moments = self.optimizer.state
        control = TrainingControl(self.run, self.config, self.optimizer)
        self.publish(lr=1e-5, entropy=.03, save_every=6, eval_every=0, eval_full_every=40)
        self.assertTrue(control.keep_running(100))
        self.assertEqual(self.optimizer.param_groups[0]['lr'],1e-5)
        self.assertIs(self.optimizer.state,moments)
        self.assertEqual(self.config['entropy'],.03)
        self.assertEqual(self.config['save_every'],6)
        self.assertEqual(self.config['eval_every'],0)
        self.assertEqual(self.config['eval_full_every'],40)

    def test_both_deadlines_change_from_same_publication(self):
        before = time.time()+2
        atomic_json(self.run/'supervisor.json',dict(deadline=before))
        control = TrainingControl(self.run, self.config, self.optimizer)
        deadline = before+7200
        self.publish(deadline=deadline)
        self.assertTrue(control.keep_running(1))
        self.assertEqual(control.deadline,deadline)
        self.assertEqual(DeadlineControl(self.run).refresh(before),deadline)

    def test_checkpoint_resume_and_missing_file_keep_applied_scalars(self):
        original = copy.deepcopy(self.config)
        control = TrainingControl(self.run, self.config, self.optimizer)
        self.publish(lr=1e-5)
        control.keep_running(1)
        checkpoint = dict(training_control=control.state(),config=copy.deepcopy(self.config))
        (self.run/'training_control.json').unlink()
        restore_config(original,checkpoint)
        restored = TrainingControl(self.run,original,self.optimizer,checkpoint)
        restored.keep_running(2)
        self.assertEqual(original['lr'],1e-5)
        original['lr']=.2
        with self.assertRaises(ValueError):restore_config(original,checkpoint)

    def test_bad_json_unknown_fields_and_stale_revision_keep_last_good(self):
        reader=PlanReader(self.run)
        self.publish(2,lr=1e-5)
        reader.refresh()
        good=copy.deepcopy(reader.plan)
        for raw in ('{bad',json.dumps(dict(version=1,revision=3,parameters={'width':512})),
                    json.dumps(dict(version=1,revision=1,parameters={'lr':.1}))):
            (self.run/'training_control.json').write_text(raw)
            reader.refresh()
            self.assertEqual(reader.plan,good)
            self.assertIsNotNone(reader.error)

    def test_unchanged_boundaries_do_not_parse_or_write_files(self):
        from unittest.mock import patch
        control=TrainingControl(self.run,self.config,self.optimizer)
        self.publish(lr=1e-5)
        control.keep_running(1)
        with (patch.object(Path,'read_text',side_effect=AssertionError('unexpected parse')),
              patch('sc2shop.rl.training_control.atomic_json',side_effect=AssertionError('unexpected write'))):
            control.keep_running(2)

    def test_validation(self):
        for parameters in ({'lr':0},{'lr':float('nan')},{'entropy':-1},{'save_every':0},
                           {'eval_every':1.5},{'deadline':False},{'workers':10},{'clip':0},{'epochs':0},
                           {'minibatch':1.5},{'gae_lambda':1.1},{'max_grad_norm':0},
                           {'storage_budget_bytes':100,'storage_reserve_bytes':100}):
            with self.subTest(parameters=parameters),self.assertRaises(ValueError):
                normalize(dict(version=1,revision=1,parameters=parameters))

    def extended(self, **overrides):
        config = dict(self.config, clip=.2, target_kl=.03, epochs=4, minibatch=128, gae_lambda=.95,
                      value_coef=.5, max_grad_norm=.5, kl_probe_states=0, reference_kl_coef=0.,
                      reference_kl_decay_updates=1000, algorithm='ppo', updates=1000,
                      storage_budget_bytes=0, storage_reserve_bytes=100, history_interval_seconds=0,
                      history_max_count=24)
        config.update(overrides)
        return config, supported_keys(config)

    def test_extended_learner_controls_apply_at_the_boundary(self):
        config, keys = self.extended()
        self.assertNotIn('reference_kl_coef', keys)
        self.assertFalse(any(k.startswith('ppg_') for k in keys))
        control = TrainingControl(self.run, config, self.optimizer, keys=keys)
        self.publish(clip=.1, epochs=2, minibatch=256, value_coef=.25, max_grad_norm=1., updates=2000,
                     target_kl=.02, gae_lambda=.9)
        control.keep_running(1)
        for key, value in dict(clip=.1, epochs=2, minibatch=256, value_coef=.25, max_grad_norm=1.,
                               updates=2000, target_kl=.02, gae_lambda=.9).items():
            self.assertEqual(config[key], value, key)
        receipt = json.loads((self.run/'training_control_status.json').read_text())
        self.assertIsNone(receipt['error'])
        self.assertIn('max_grad_norm', receipt['supported'])

    def test_reference_and_ppg_controls_only_when_they_exist(self):
        _, keys = self.extended(reference_kl_coef=.1, algorithm='ppg', ppg_policy_updates=4,
                                ppg_aux_epochs=6, ppg_clone_coef=1.)
        self.assertIn('reference_kl_coef', keys)
        self.assertIn('ppg_aux_epochs', keys)

    def test_legacy_runtime_reports_keys_it_does_not_apply(self):
        config, _ = self.extended()
        control = TrainingControl(self.run, config, self.optimizer)
        self.publish(lr=1e-5, clip=.1)
        control.keep_running(1)
        self.assertEqual(config['lr'], 1e-5)
        self.assertEqual(config['clip'], .2)
        receipt = json.loads((self.run/'training_control_status.json').read_text())
        self.assertIn('clip', receipt['error'])

    def test_checkpoint_from_legacy_runtime_resumes_with_extended_keys(self):
        legacy = TrainingControl(self.run, dict(self.config), self.optimizer)
        self.publish(lr=1e-5)
        legacy.keep_running(1)
        config, keys = self.extended()
        checkpoint = dict(training_control=legacy.state(), config=dict(config, lr=1e-5))
        restore_config(config, checkpoint, keys)
        self.assertEqual(config['lr'], 1e-5)
        restored = TrainingControl(self.run, config, self.optimizer, checkpoint, keys)
        self.assertEqual(restored.base['lr'], 5e-5)
        self.assertEqual(restored.base['clip'], .2)

    def test_publisher_refuses_keys_the_runtime_does_not_apply(self):
        from scripts.training.training_control import check_supported
        check_supported(self.run, {'lr': 1e-5, 'deadline': 1.})
        with self.assertRaises(ValueError):check_supported(self.run, {'clip': .1})
        atomic_json(self.run/'training_control_status.json', dict(supported=['lr', 'clip', 'deadline']))
        check_supported(self.run, {'clip': .1})

    def test_import_accepts_parameter_patch_or_exported_plan(self):
        from scripts.training.training_control import parameter_patch
        self.assertEqual(parameter_patch({'lr':1e-5}),{'lr':1e-5})
        self.assertEqual(parameter_patch(dict(version=1,revision=7,parameters={'entropy':.03})),{'entropy':.03})
        with self.assertRaises(ValueError):parameter_patch({'workers':32})


if __name__=='__main__':unittest.main()
