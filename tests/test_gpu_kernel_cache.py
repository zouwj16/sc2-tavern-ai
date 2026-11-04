"""CUDA compilation cache boundary tests without invoking a compiler."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


@unittest.skipIf(os.name=='nt','CUDA server cache uses Linux file locks')
class KernelCacheTest(unittest.TestCase):
    def test_lineinfo_is_opt_in_and_uses_a_different_cache_entry(self):
        from sc2shop.gpu.runtime import build
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);compiler=root/'nvcc';compiler.write_text('compiler')
            def compile(command,**kwargs):Path(command[-1]).write_bytes(b'compiled')
            with patch.dict(os.environ,SC2_GPU_KERNEL_CACHE=str(root/'cache'),SC2_GPU_LINEINFO='0'),patch('sc2shop.gpu.runtime.subprocess.run',side_effect=compile) as call:
                normal=build(root/'normal',SimpleNamespace(header='tables'),str(compiler))
                self.assertNotIn('-lineinfo',call.call_args.args[0])
                with patch.dict(os.environ,SC2_GPU_LINEINFO='1'):
                    debug=build(root/'debug',SimpleNamespace(header='tables'),str(compiler))
                    self.assertIn('-lineinfo',call.call_args.args[0])
                again=build(root/'again',SimpleNamespace(header='tables'),str(compiler))
                self.assertEqual(normal,again);self.assertNotEqual(normal,debug)
                self.assertEqual(call.call_count,2)

    def test_reuse_and_input_invalidation(self):
        from sc2shop.gpu.runtime import build
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);compiler=root/'nvcc';compiler.write_text('compiler')
            def compile(command,**kwargs):Path(command[-1]).write_bytes(b'compiled')
            with patch.dict(os.environ,SC2_GPU_KERNEL_CACHE=str(root/'cache')),patch('sc2shop.gpu.runtime.subprocess.run',side_effect=compile) as call:
                a=build(root/'run-a',SimpleNamespace(header='tables-a'),str(compiler))
                b=build(root/'run-b',SimpleNamespace(header='tables-a'),str(compiler))
                self.assertEqual(a,b);self.assertEqual(call.call_count,1)
                c=build(root/'run-c',SimpleNamespace(header='tables-b'),str(compiler))
                self.assertNotEqual(a,c);self.assertEqual(call.call_count,2)
                stamp=compiler.stat().st_mtime_ns+1000000000;os.utime(compiler,ns=(stamp,stamp))
                d=build(root/'run-d',SimpleNamespace(header='tables-b'),str(compiler))
                self.assertNotEqual(c,d);self.assertEqual(call.call_count,3)

    def test_concurrent_runs_compile_once(self):
        from concurrent.futures import ThreadPoolExecutor
        import time
        from sc2shop.gpu.runtime import build
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);compiler=root/'nvcc';compiler.write_text('compiler')
            def compile(command,**kwargs):
                time.sleep(.05);Path(command[-1]).write_bytes(b'compiled')
            with patch.dict(os.environ,SC2_GPU_KERNEL_CACHE=str(root/'cache')),patch('sc2shop.gpu.runtime.subprocess.run',side_effect=compile) as call:
                with ThreadPoolExecutor(2) as pool:
                    results=list(pool.map(lambda n:build(root/str(n),SimpleNamespace(header='tables'),str(compiler)),[1,2]))
                self.assertEqual(results[0],results[1]);self.assertEqual(call.call_count,1)
                self.assertEqual(results[0].read_bytes(),b'compiled')


if __name__=='__main__':unittest.main()
