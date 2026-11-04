import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from sc2shop.rl.monitoring import atomic_json


class AtomicMonitoringTests(unittest.TestCase):
    def test_brief_reader_lock_preserves_atomic_json(self):
        import os
        replace = os.replace
        calls = []
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'status.json'
            atomic_json(path, {'update': 21})
            def locked(source, target):
                calls.append(1)
                self.assertEqual(json.loads(path.read_text()), {'update': 21})
                if len(calls) < 3: raise PermissionError('reader owns handle')
                return replace(source, target)
            with patch('sc2shop.rl.monitoring.os.replace', side_effect=locked), patch('sc2shop.rl.monitoring.time.sleep'):
                atomic_json(path, {'update': 22})
            self.assertEqual(json.loads(path.read_text()), {'update': 22})
            self.assertEqual(len(calls), 3)

    def test_permanent_error_is_not_suppressed(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'status.json'
            with patch('sc2shop.rl.monitoring.os.replace', side_effect=PermissionError('denied')) as replace, patch('sc2shop.rl.monitoring.time.sleep'):
                with self.assertRaises(PermissionError): atomic_json(path, {'update': 22})
            self.assertEqual(replace.call_count, 10)
