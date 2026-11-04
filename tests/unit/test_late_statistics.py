import unittest
from sc2shop.rl.dashboard_history import compact_evaluation
from sc2shop.rl.evaluation_metrics import aggregate


class LateStatisticsTests(unittest.TestCase):
    def test_total_reward_is_not_late_power(self):
        row = dict(status='complete', early_statistics={'mean': 1},
                   statistics={'mean': 80000}, episodes=[
                       dict(late_objective=40000), dict(late_objective=42000)])
        fixed = compact_evaluation(row)
        self.assertEqual(fixed['late_statistics']['mean'], 41000)
        self.assertEqual(fixed['statistics']['mean'], 80000)

    def test_missing_measurements_do_not_use_objective(self):
        self.assertNotIn('late_statistics', aggregate([dict(objective=80000)]))
