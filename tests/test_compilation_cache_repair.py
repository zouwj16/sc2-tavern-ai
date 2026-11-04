"""Reproduce the installed JAX LRU failure after an interrupted paired write."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

from sc2shop.launching.compilation_cache import repair_metadata


class CompilationCacheRepairTest(unittest.TestCase):
    def test_preserves_payload_and_existing_age_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder=Path(temporary)
            (folder/'orphan-cache').write_bytes(b'original executable bytes')
            (folder/'valid-cache').write_bytes(b'existing executable')
            (folder/'valid-atime').write_bytes((123).to_bytes(8,'little'))
            expected_age=(folder/'orphan-cache').stat().st_mtime_ns
            report=repair_metadata(folder)
            self.assertEqual(report,dict(repaired=['orphan-cache'],lock_busy=False))
            self.assertEqual((folder/'orphan-cache').read_bytes(),b'original executable bytes')
            self.assertEqual(int.from_bytes((folder/'orphan-atime').read_bytes(),'little'),expected_age)
            self.assertEqual((folder/'valid-atime').read_bytes(),(123).to_bytes(8,'little'))
            self.assertEqual(repair_metadata(folder),dict(repaired=[],lock_busy=False))

    @unittest.skipUnless(importlib.util.find_spec('jax'),'optional JAX backend')
    def test_actual_lru_can_write_and_read_after_repair(self):
        from jax._src.lru_cache import LRUCache
        with tempfile.TemporaryDirectory() as temporary:
            folder=Path(temporary);cache=LRUCache(temporary,max_size=4096)
            (folder/'orphan-cache').write_bytes(b'old executable')
            with self.assertRaises(FileNotFoundError):cache.put('next',b'new executable')
            repair_metadata(folder)
            cache.put('next',b'new executable')
            self.assertEqual(cache.get('orphan'),b'old executable')
            self.assertEqual(cache.get('next'),b'new executable')


if __name__=='__main__':unittest.main()
