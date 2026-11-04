import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from sc2shop.rl.monitoring import Monitor
from sc2shop.rl.dashboard import Data


class LiveMonitoringTests(unittest.TestCase):
    def test_independent_rates_and_half_second_updates(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch('sc2shop.rl.monitoring.time.time', return_value=100):
                monitor = Monitor(folder, enabled=False)
                monitor.status('sampling', samples_done=0, samples_target=1000)
            path = Path(folder)/'status.json'
            for stamp, done in [(100.2, 100), (100.5, 300), (101, 600)]:
                with patch('sc2shop.rl.monitoring.time.time', return_value=stamp):
                    monitor.status('sampling', samples_done=done)
            state = json.loads(path.read_text())
            self.assertEqual(state['sampling_samples_per_second'], 600)
            self.assertEqual(state['phase_started_at'], 100)
            with patch('sc2shop.rl.monitoring.time.time', return_value=101.1):
                monitor.status('optimizing', optimizer_samples_done=0, optimizer_samples_target=4000)
            with patch('sc2shop.rl.monitoring.time.time', return_value=102.1):
                monitor.status('optimizing', optimizer_samples_done=2000)
            state = json.loads(path.read_text())
            self.assertAlmostEqual(state['optimizer_samples_per_second'], 2000)
            self.assertEqual(state['sampling_samples_per_second'], 600)
            self.assertEqual(state['heartbeat'], 102.1)
            monitor.training(dict(samples_per_second=200, steps=1000, update_seconds=5,
                                  sampling_samples_per_second=600, optimizer_samples_per_second=2000))
            self.assertEqual(monitor.state['overall_samples_per_second'], 200)
            self.assertEqual(monitor.state['last_sampling_samples_per_second'], 600)

    def test_live_endpoint_only_reads_status_and_rejects_traversal(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'run'; path.mkdir()
            (path/'status.json').write_text('{"phase":"sampling","samples_done":128}')
            data = Data(folder)
            with patch.object(data, 'snapshot', side_effect=AssertionError('full history read')), \
                    patch.object(data.history, 'runs', side_effect=AssertionError('metadata scan')):
                result = data.live(['run'])
            self.assertEqual(result['runs'][0]['status']['samples_done'], 128)
            with self.assertRaises(ValueError):
                data.live(['../outside'])


if __name__ == '__main__':
    unittest.main()
