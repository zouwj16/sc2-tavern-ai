import unittest

from sc2shop.gpu.schedules import learning_rate, entropy_coefficient, reference_coefficient, distillation_learning_rate


class LearningRateScheduleTest(unittest.TestCase):
    def test_distillation_time_schedule_and_explicit_cycle_budget(self):
        profile=dict(hours=1,learning_rate=.0002,learning_rate_schedule=[(.3,.00016),(.88,.000017)])
        self.assertEqual(distillation_learning_rate(profile,512,0),.0002)
        self.assertEqual(distillation_learning_rate(profile,512,1080),.00016)
        self.assertEqual(distillation_learning_rate(profile,1024,3600),.000017)
        self.assertEqual(distillation_learning_rate(dict(profile,max_cycles=512),256,0),.00016)

    def test_distillation_exponential_endpoints_midpoint_and_resume(self):
        profile=dict(hours=1,learning_rate=2e-4,learning_rate_decay='exponential')
        self.assertEqual(distillation_learning_rate(profile,0,-10),2e-4)
        self.assertEqual(distillation_learning_rate(profile,0,0),2e-4)
        self.assertAlmostEqual(distillation_learning_rate(profile,0,1800),(2e-4*2e-5)**.5)
        self.assertEqual(distillation_learning_rate(profile,0,3600),2e-5)
        self.assertEqual(distillation_learning_rate(profile,0,7200),2e-5)
        self.assertEqual(distillation_learning_rate(profile,0,1200+600),distillation_learning_rate(profile,0,1800))
        self.assertAlmostEqual(distillation_learning_rate(dict(profile,max_cycles=512),256,0),(2e-4*2e-5)**.5)
        self.assertAlmostEqual(distillation_learning_rate(dict(profile,hours=2),0,3600),(2e-4*2e-5)**.5)

    def test_distillation_exponential_rejects_invalid_rates(self):
        profile=dict(hours=1,learning_rate=2e-4,learning_rate_decay='exponential')
        for value in (0,-1,float('nan'),float('inf'),True):
            with self.subTest(value=value),self.assertRaises(ValueError):
                distillation_learning_rate(dict(profile,learning_rate_final=value),0,1800)
        with self.assertRaises(ValueError):distillation_learning_rate(dict(profile,learning_rate_decay='unknown'),0,1)

    def test_current_distillation_defaults_are_exponential(self):
        import json
        from pathlib import Path
        root=Path(__file__).resolve().parents[1]
        for name,final in (('distill.json',2e-5),):
            profile=json.loads((root/'configs/training'/name).read_text('utf8'))
            self.assertEqual(profile['learning_rate_decay'],'exponential')
            self.assertEqual(profile['learning_rate_final'],final)
            self.assertNotIn('learning_rate_schedule',profile)
            self.assertEqual(distillation_learning_rate(profile,0,profile['hours']*3600),final)

    def test_reference_decays_in_training_time(self):
        profile = dict(reference_kl_coef=.3,reference_kl_decay_seconds=300)
        for seconds, expected in ((0,.3),(150,.15),(300,0.),(7200,0.)):
            self.assertAlmostEqual(reference_coefficient(profile,seconds),expected)
        self.assertEqual(reference_coefficient(profile,100+200),0.)
        self.assertEqual(reference_coefficient(dict(reference_kl_coef=0.),100),0.)
        self.assertAlmostEqual(reference_coefficient(dict(profile,reference_kl_decay_seconds=600),300),.15)

    def test_reference_anchor_persists_by_default_and_after_resume(self):
        for profile in (dict(reference_kl_coef=.3),dict(reference_kl_coef=.3,reference_kl_decay_seconds=0)):
            for seconds in (0,300,14400,7200+7200):
                self.assertEqual(reference_coefficient(profile,seconds),.3)

    def test_entropy_fixed_and_time_decay(self):
        for seconds in (0, 3600, 7200, 8000):
            self.assertAlmostEqual(entropy_coefficient(dict(entropy=.02), seconds, 7200), .02)
        profile = dict(entropy=.05, entropy_final=.01)
        for seconds, expected in ((0, .05), (3600, (.05*.01)**.5), (7200, .01), (8000, .01)):
            self.assertAlmostEqual(entropy_coefficient(profile, seconds, 7200), expected)
        self.assertEqual(entropy_coefficient(profile, 2400+1200, 7200),
                         entropy_coefficient(profile, 3600, 7200))

    def test_time_budget_and_resume(self):
        profile = dict(lr=3e-4, lr_final=1e-4)
        for seconds, expected in ((0, 3e-4), (3600, 2e-4), (7200, 1e-4), (7210, 1e-4)):
            self.assertAlmostEqual(learning_rate(profile, seconds, 7200), expected)
        self.assertEqual(learning_rate(profile, 2400 + 1200, 7200),
                         learning_rate(profile, 3600, 7200))

    def test_existing_fixed_rate_and_explicit_override(self):
        self.assertEqual(learning_rate(dict(lr=7e-5), 3600, 7200), 7e-5)
        self.assertAlmostEqual(learning_rate(dict(lr=5e-4, lr_final=1e-4), 3600, 7200), 3e-4)
