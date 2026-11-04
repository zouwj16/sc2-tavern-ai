"""Diagnostic failures must never replace the original environment failure."""
import unittest
from unittest.mock import patch

from sc2shop.native.state import InvalidAction
from sc2shop.rl.sampling.vector import Slot, VectorEnv, WorkerFailure, _failure_payload
from tests.rule_data import requires_rule_data


@requires_rule_data
class SamplingFailureTests(unittest.TestCase):
    def test_serial_replay_failure_retains_original_rule_error(self):
        with VectorEnv(1, {'backend': 'native'}, 17, parallel=False) as vector:
            vector.call('reset')
            with patch.object(vector.slots[0].env, 'replay_state', side_effect=MemoryError('snapshot unavailable')), \
                 patch.object(vector.slots[0].env, '_step', side_effect=InvalidAction('rule failure')):
                with self.assertRaises(WorkerFailure) as caught:
                    vector.call('step', [53])
            failure = caught.exception.payload
            self.assertEqual(failure['error_type'], 'InvalidAction')
            self.assertFalse(failure['retryable'])
            self.assertIsNone(failure['replay'])
            self.assertEqual(failure['replay_error']['error_type'], 'MemoryError')
            self.assertIn('InvalidAction', failure['traceback'])
            self.assertNotIn('snapshot unavailable', failure['traceback'])
            self.assertEqual(failure['failed_command'], ('step', 53))

    def test_internal_sampler_does_not_rescan_the_returned_mask(self):
        with VectorEnv(1, {'backend': 'native'}, 17, parallel=False) as vector:
            vector.call('reset')
            slot = vector.slots[0]
            step = slot.stepper.step
            def stuck(index):
                obs, *rest = step(index)
                return (dict(obs, mask=obs['mask'] & False), *rest)
            legal = int(slot.stepper.mask.nonzero()[0][0])
            with patch.object(slot.stepper, 'step', side_effect=stuck):
                result = vector.call('step', [legal])
            self.assertFalse(result[0][0]['mask'].any())

    def test_diagnostic_write_failure_preserves_replay_and_retry_classification(self):
        slot = Slot({'backend': 'native'}, 17, 1)
        slot.command('reset')
        for error in (InvalidAction('rule failure'), TimeoutError('transport failure')):
            with self.subTest(error=type(error).__name__):
                try:
                    raise error
                except Exception as caught:
                    with patch('sc2shop.rl.monitoring.atomic_json', side_effect=OSError('disk unavailable')):
                        failure = _failure_payload(slot, 'step', 53, caught, environment=2,
                                                   config={'backend': 'native'}, failure_dir='unused')
                self.assertEqual(failure['error_type'], type(error).__name__)
                self.assertEqual(failure['retryable'], isinstance(error, TimeoutError))
                self.assertEqual(failure['environment'], 2)
                self.assertEqual(failure['replay']['seed'], 17)
                self.assertEqual(failure['diagnostic_write_error'], 'disk unavailable')


if __name__ == '__main__':
    unittest.main()
