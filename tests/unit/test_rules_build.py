import hashlib
import importlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sc2shop.rules_build import BuildError, MapEntry, UnsupportedMap, plan
from sc2shop.rules_build.supported import load, require

build_module = importlib.import_module('sc2shop.rules_build.build')


def entry(sha='a' * 64, version='v1.3.5.16'):
    return MapEntry(version=version, label='test', map_sha256=sha,
                    rules_fingerprint='b' * 64)


class SupportedMapTests(unittest.TestCase):
    def test_manifest_round_trip_and_lookup(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'maps.json'
            path.write_text(json.dumps({'format_version': 1, 'maps': [entry().to_dict()]}))
            entries = load(path)
            self.assertEqual(entries[0].version, 'v1.3.5.16')
            bad = dict(version='v1.3.5.17', label='test', map_sha256='a' * 64,
                       rules_fingerprint='b' * 64)
            path.write_text(json.dumps({'format_version': 1, 'maps': [bad]}))
            load(path)

    def test_require_checks_hash_and_version(self):
        with tempfile.TemporaryDirectory() as folder:
            map_path = Path(folder)/'map.SC2Map'
            map_path.write_bytes(b'not-a-real-map')
            sha = hashlib.sha256(map_path.read_bytes()).hexdigest()
            entries = (entry(sha),)
            self.assertEqual(require(map_path, entries=entries).map_sha256, sha)
            with self.assertRaises(UnsupportedMap):
                require(map_path, version='v1.3.5.17', entries=entries)
            with self.assertRaises(UnsupportedMap):
                require(map_path, entries=(entry('c' * 64),))

    def test_plan_is_ordered_and_requires_directories(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            map_path = root/'map.SC2Map'
            map_path.write_bytes(b'map')
            with patch.object(build_module, 'require', return_value=entry()):
                with self.assertRaises(BuildError):
                    plan(map_path, root/'out', root/'missing', root)
                (root/'rules').mkdir()
                value = plan(map_path, root/'out', root/'rules', root)
            self.assertIn('extract_map.py', value.commands[0][1])
            self.assertIn('assemble', value.commands[1])
            self.assertEqual(value.entry.version, 'v1.3.5.16')


if __name__ == '__main__':
    unittest.main()
