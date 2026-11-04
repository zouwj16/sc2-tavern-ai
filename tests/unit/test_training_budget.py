from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from sc2shop.gpu.training_budget import activate, remaining_plan
from sc2shop.launching.gpu import read, write


class TrainingBudgetTest(unittest.TestCase):
    def test_checkpoint_clock_wins_over_later_failed_status_and_expired_deadline(self):
        plan=remaining_plan(dict(hours=4,deadline=100),dict(training_seconds=3866.2798242699355,update=500),
                            dict(training_seconds=3900,target_training_seconds=14400,deadline=100),
                            dict(parameters=dict(deadline=100)))
        self.assertAlmostEqual(plan['remaining_seconds'],10533.720175730064)

    def test_repeated_restore_does_not_restart_budget_or_count_downtime(self):
        config=dict(hours=4,resume_total_training_seconds=14400,resume_checkpoint='backup',deadline=200)
        receipt=dict(checkpoint='backup',deadline=500)
        plan=remaining_plan(config,dict(training_seconds=5000),{},dict(parameters=dict(deadline=500)),receipt)
        self.assertEqual(plan['remaining_seconds'],9400)
        extension=remaining_plan(config,dict(training_seconds=5000),{},dict(parameters=dict(deadline=4100)),receipt)
        self.assertEqual(extension['remaining_seconds'],13000)

    def test_activation_after_slow_setup_preserves_entropy_and_publishes_exact_remaining(self):
        with tempfile.TemporaryDirectory() as temp:
            run=Path(temp)
            write(run/'training_control.json',dict(version=1,revision=3,parameters=dict(deadline=50,entropy=.023)))
            config=dict(hours=4,resume_total_training_seconds=14400,resume_checkpoint='full-state')
            with patch('sc2shop.gpu.training_budget.time.time',return_value=1000):
                deadline=activate(run,config,3866)
            self.assertEqual(deadline,11534)
            plan=read(run/'training_control.json')
            self.assertEqual(plan['revision'],4)
            self.assertEqual(plan['parameters'],dict(deadline=11534,entropy=.023))
            self.assertEqual(read(run/'resume_budget_clock.json')['annealing_hours'],4)
            self.assertEqual(config,dict(hours=4,resume_total_training_seconds=14400,resume_checkpoint='full-state'))

    def test_explicit_stop_during_setup_is_not_overridden(self):
        with tempfile.TemporaryDirectory() as temp:
            run=Path(temp);(run/'auto_recovery').mkdir();write(run/'auto_recovery/user_stop.json',{})
            write(run/'training_control.json',dict(version=1,revision=1,parameters=dict(deadline=100)))
            self.assertEqual(activate(run,dict(resume_total_training_seconds=14400,hours=4),500),100)
            self.assertEqual(read(run/'training_control.json')['revision'],1)

    def test_invalid_saved_time_is_rejected(self):
        for used in [-1,float('nan'),float('inf')]:
            with self.subTest(used=used),self.assertRaises(ValueError):
                remaining_plan(dict(hours=4),dict(training_seconds=used),{})


if __name__=='__main__':unittest.main()
