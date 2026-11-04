import hashlib
import json
from pathlib import Path
import sys
import sysconfig
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from sc2shop.native.compiled_backend import verify_native_backend


class CompiledBackendTests(unittest.TestCase):
    def test_rejects_fallback_corruption_source_drift_and_wrong_abi(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); native=root/'native'; (native/'data').mkdir(parents=True)
            source=native/'example.py'; source.write_bytes(b'source')
            binary=native/'example.so'; binary.write_bytes(b'binary')
            manifest=dict(cache_tag=sys.implementation.cache_tag,soabi=sysconfig.get_config_var('SOABI'),
                modules=dict(example=dict(binary='native/example.so',sha256=hashlib.sha256(b'binary').hexdigest(),
                                          source_sha256=hashlib.sha256(b'source').hexdigest())))
            path=native/'data/native_backend.json'; path.write_text(json.dumps(manifest),'utf8')
            with patch('sc2shop.native.compiled_backend.importlib.import_module',return_value=SimpleNamespace(__file__=str(binary))):
                self.assertEqual(verify_native_backend(root),manifest)
                binary.write_bytes(b'changed')
                with self.assertRaisesRegex(RuntimeError,'extension changed'):verify_native_backend(root)
                binary.write_bytes(b'binary');source.write_bytes(b'changed')
                with self.assertRaisesRegex(RuntimeError,'source/binary mismatch'):verify_native_backend(root)
                source.write_bytes(b'source')
            with patch('sc2shop.native.compiled_backend.importlib.import_module',return_value=SimpleNamespace(__file__=str(source))):
                with self.assertRaisesRegex(RuntimeError,'not loaded'):verify_native_backend(root)
            manifest['cache_tag']='wrong-abi';path.write_text(json.dumps(manifest),'utf8')
            with self.assertRaisesRegex(RuntimeError,'ABI mismatch'):verify_native_backend(root)
