import unittest
from sc2shop.gpu.update_budget import UpdateBudget


class UpdateBudgetTest(unittest.TestCase):
    def config(self):
        return dict(max_updates=768, evaluation_updates=32, checkpoint_updates=16, reference_decay_updates=32)

    def test_exact_schedule_and_service_boundaries(self):
        budget=UpdateBudget(self.config())
        profile=dict(entropy=.04,entropy_final=.01,lr=3e-5,reference_kl_coef=.3)
        before=budget.scalars(profile,0);last=budget.scalars(profile,767)
        self.assertEqual(before,dict(progress=0.,entropy=.04,lr=3e-5,reference=.3))
        self.assertEqual(last,dict(progress=1.,entropy=.01,lr=3e-5,reference=0.))
        self.assertGreater(budget.scalars(profile,31)['reference'],0.)
        self.assertEqual(budget.scalars(profile,32)['reference'],0.)
        self.assertTrue(budget.active(767));self.assertFalse(budget.active(768))
        self.assertEqual([i for i in range(769) if budget.due(i,budget.evaluation)],list(range(32,769,32)))
        self.assertFalse(budget.due(0,16))

    def test_invalid_or_ambiguous_budgets_rejected(self):
        for changes in (dict(max_updates=True),dict(max_updates=0),dict(max_updates=767),
                        dict(value_warmup=True),dict(stage_continuation=True)):
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                UpdateBudget(dict(self.config(),**changes))

    def test_zero_reference_decay_keeps_the_initial_policy_anchor(self):
        budget=UpdateBudget(dict(self.config(),reference_decay_updates=0))
        for completed in (0,32,767):
            self.assertEqual(budget.scalars(dict(entropy=.04,lr=3e-5,reference_kl_coef=.3),completed)['reference'],.3)

    def test_user_stop_is_distinct_from_completing_the_fixed_budget(self):
        budget=UpdateBudget(self.config())
        self.assertIsNone(budget.exit_reason(192,None,100.))
        self.assertIsNone(budget.exit_reason(192,101.,100.))
        self.assertEqual(budget.exit_reason(192,100.,100.),'user_stop')
        self.assertEqual(budget.exit_reason(192,99.,100.),'user_stop')
        self.assertEqual(budget.exit_reason(768,99.,100.),'budget_complete')
