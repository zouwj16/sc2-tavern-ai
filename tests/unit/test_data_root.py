import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sc2shop.paths

from sc2shop.paths import resolve_data_root, require_runtime_data, missing_runtime_data
from tests.rule_data import requires_rule_data


class DataRootTests(unittest.TestCase):
    @requires_rule_data
    def test_bundled_rules_are_resolved_without_environment_configuration(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(resolve_data_root(), Path(sc2shop.paths.__file__).resolve().parent/'rules')
            self.assertEqual(missing_runtime_data(), [])

    def test_explicit_root_takes_priority_over_environment(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.dict(os.environ, {'SC2SHOP_DATA_ROOT': str(Path(folder)/'configured')}):
                self.assertEqual(resolve_data_root(folder), Path(folder).resolve())
                self.assertEqual(resolve_data_root(), (Path(folder)/'configured').resolve())

    def test_code_only_checkout_reports_required_external_data(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertIn('extracted/MapScript.galaxy', missing_runtime_data(folder))
            with self.assertRaisesRegex(FileNotFoundError, 'SC2SHOP_DATA_ROOT'):
                require_runtime_data(folder)
