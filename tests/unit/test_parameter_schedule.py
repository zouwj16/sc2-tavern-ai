import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from sc2shop.rl.parameter_schedule import normalize, ParameterSchedule, value_at
from sc2shop.rl.training_control import TrainingControl, restore_config


class ScheduleTests(unittest.TestCase):
    def test_exponential_endpoints_geometric_midpoint_resume_and_override(self):
        config=self.config();config['parameter_schedules']['entropy'].update(final=.01,curve='exponential')
        optimizer=SimpleNamespace(param_groups=[dict(lr=1e-4)])
        schedule=ParameterSchedule(config,100)
        for progress,expected in [(0,.1),(.25,.1*10**(-.25)),(.5,.1*10**(-.5)),(1,.01),(2,.01)]:
            schedule.apply(config,optimizer,100+43200*progress,{})
            self.assertAlmostEqual(config['entropy'],expected)
        state=schedule.state();resumed=ParameterSchedule(self.config()|{'parameter_schedules':config['parameter_schedules']},999,state)
        resumed.apply(config,optimizer,100+21600,{})
        self.assertAlmostEqual(config['entropy'],.0316227766016838)
        self.assertAlmostEqual(config['lr'],6.25e-5)
        config['entropy']=.05;resumed.apply(config,optimizer,100+32400,{'entropy':.05})
        self.assertEqual(config['entropy'],.05)
        with self.assertRaises(ValueError):normalize({'entropy':dict(initial=.1,final=0,seconds=1,curve='exponential')})

    def config(self):
        return dict(lr=1e-4, entropy=.1, hours=12, save_every=5, eval_every=5, eval_full_every=25,
            parameter_schedules=dict(lr=dict(initial=1e-4,final=2.5e-5,seconds=43200),
                                     entropy=dict(initial=.1,final=.02,seconds=43200)))

    def test_clock_endpoints_resume_and_manual_override_keep_adam_state(self):
        with TemporaryDirectory() as directory:
            run=Path(directory); origin=100000.
            (run/'supervisor.json').write_text(json.dumps(dict(deadline=origin+43200)))
            config=self.config(); optimizer=SimpleNamespace(param_groups=[dict(lr=1e-4)],state={'moments':object()})
            moments=optimizer.state
            with patch('sc2shop.rl.training_control.time.time',return_value=origin):
                control=TrainingControl(run,config,optimizer);control.keep_running(100)
            self.assertEqual((config['lr'],config['entropy']),(1e-4,.1))
            with patch('sc2shop.rl.training_control.time.time',return_value=origin+21600):
                control.keep_running(101)
            self.assertAlmostEqual(config['lr'],6.25e-5);self.assertAlmostEqual(config['entropy'],.06)
            checkpoint=dict(config=copy.deepcopy(config),training_control=control.state())
            restored=self.config();restore_config(restored,checkpoint)
            with patch('sc2shop.rl.training_control.time.time',return_value=origin+32400):
                control=TrainingControl(run,restored,optimizer,checkpoint);control.keep_running(102)
            self.assertAlmostEqual(restored['lr'],4.375e-5);self.assertAlmostEqual(restored['entropy'],.04)
            self.assertIs(optimizer.state,moments)
            with patch('sc2shop.rl.training_control.time.time',return_value=origin+43200):
                self.assertFalse(control.keep_running(103))
            self.assertEqual((restored['lr'],restored['entropy']),(2.5e-5,.02))
            (run/'training_control.json').write_text(json.dumps(dict(version=1,revision=1,parameters=dict(lr=8e-5))))
            with patch('sc2shop.rl.training_control.time.time',return_value=origin+44000):
                control.keep_running(104)
            self.assertEqual(optimizer.param_groups[0]['lr'],8e-5)
            self.assertEqual(restored['entropy'],.02)
            latest=dict(config=copy.deepcopy(restored),training_control=control.state())
            restore_config(self.config(),latest)

    def test_invalid_schedule_or_changed_resume_spec_is_rejected(self):
        for value in [[],dict(clip={}),dict(lr=dict(initial=1e-4,final=0,seconds=1)),
                      dict(entropy=dict(initial=.1,final=.2,seconds=10)),
                      dict(lr=dict(initial=1e-4,final=2e-5,seconds=float('nan')))]:
            with self.subTest(value=value),self.assertRaises(ValueError):normalize(value)
        from sc2shop.rl.parameter_schedule import ParameterSchedule
        config=self.config();old=ParameterSchedule(config,0).state()
        config['parameter_schedules']['lr']['seconds']=1
        with self.assertRaises(ValueError):ParameterSchedule(config,0,old)
