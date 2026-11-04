import json
from pathlib import Path
import tempfile
import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest('Optional training dependencies missing')

from sc2shop.rl.evaluation import make_suite, packs_for_seed, statistics, paired_comparison
from sc2shop.rl.monitoring import atomic_json, diagnostics, Monitor
from sc2shop.rl.dashboard import Data
from tests.rule_data import requires_rule_data


class EvaluationTests(unittest.TestCase):
    def test_suite_coverage_reproducibility_and_separation(self):
        full = make_suite('full',45,11_000_000)
        self.assertEqual(full,make_suite('full',45,11_000_000))
        self.assertEqual(len({tuple(c['packs']) for c in full['cases']}),45)
        quick = make_suite('quick',12,10_000_000)
        self.assertEqual(set(x for c in quick['cases'] for x in c['packs']),set(range(1,13)))
        self.assertFalse({c['seed'] for c in quick['cases']} & {c['seed'] for c in full['cases']})
        for c in full['cases']: self.assertEqual(tuple(c['packs']),packs_for_seed(c['seed']))

    def test_confidence_and_iqm(self):
        s = statistics([1,2,3,100])
        self.assertEqual(s['iqm'],2.5)
        self.assertEqual(s,statistics([1,2,3,100]))
        self.assertIsNone(statistics([4])['ci_low'])
        constant = statistics([7]*8)
        self.assertEqual((constant['ci_low'],constant['ci_high']),(7.,7.))
        with self.assertRaises(ValueError): statistics([float('nan')])

    def test_paired_not_unpaired_and_zero_baseline(self):
        baseline = [dict(seed=1,objective=0,packs=[1]),dict(seed=2,objective=100,packs=[1])]
        policy = [dict(seed=2,objective=110,packs=[1]),dict(seed=1,objective=10,packs=[1])]
        paired = paired_comparison(policy,baseline)
        self.assertEqual(paired['mean_delta'],10)
        self.assertEqual((paired['ci_low'],paired['ci_high']),(10.,10.))
        self.assertEqual(paired['ratio_cases'],1)
        policy[0]['packs']=[2]
        with self.assertRaises(ValueError): paired_comparison(policy,baseline)

    def test_metrics_zero_variance_and_action_count(self):
        stats = diagnostics([0,0],[1,1],[.1,.2],[0,1],
                            [{'mask':np.array([True,False])},{'mask':np.array([True,True])}],
                            [{'kind':'buy'},{'kind':'sell'}])
        self.assertIsNone(stats['explained_variance'])
        self.assertEqual(stats['value_rmse'],1.)
        self.assertEqual(stats['action_fraction'],{'buy':.5,'sell':.5})

    def test_monitor_atomic_status_and_dashboard_torn_tail(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)/'example'; run.mkdir()
            monitor = Monitor(run,enabled=False)
            monitor.status('sampling',force=True,steps=12)
            atomic_json(run/'config.json',{'envs':2})
            (run/'metrics.jsonl').write_text('{"update":1,"steps":12,"episodes":[]}\n{"update":',encoding='utf8')
            data = Data(folder); data.hardware=lambda:{}
            snapshot = data.snapshot('example')
            self.assertEqual(len(snapshot['metrics']),1)
            self.assertEqual(snapshot['status']['steps'],12)
            with self.assertRaises(ValueError): data.snapshot('../outside')
            monitor.close()


if __name__ == '__main__': unittest.main()
