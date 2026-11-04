import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
import torch

from sc2shop.gpu.checkpoint_writer import CheckpointWriter, write


class CheckpointWriterTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_writer_reuses_buffers_only_after_publication_and_releases_obsolete_shapes(self):
        with tempfile.TemporaryDirectory() as folder:
            writer=CheckpointWriter();value=torch.arange(4096,device='cuda',dtype=torch.float32)
            try:
                first=Path(folder)/'first.pt';latest=Path(folder)/'latest.pt'
                writer.save(first,dict(worlds=value,model={'weight':value[:16]}));writer.flush()
                addresses={k:v.data_ptr() for k,v in writer.buffers.items()}
                for i in range(1,13):
                    value.add_(1)
                    writer.save(latest,dict(worlds=value,model={'weight':value[:16]}));writer.flush()
                    self.assertEqual({k:v.data_ptr() for k,v in writer.buffers.items()},addresses)
                torch.testing.assert_close(torch.load(first,weights_only=False)['worlds'],torch.arange(4096,dtype=torch.float32))
                torch.testing.assert_close(torch.load(latest,weights_only=False)['worlds'],torch.arange(4096,dtype=torch.float32)+12)
                writer.save(latest,dict(worlds=value[:8]));writer.flush()
                self.assertEqual(set(writer.buffers),{('worlds',)})
                self.assertEqual(writer.buffers[('worlds',)].shape,(8,))
            finally:writer.close()
            self.assertEqual(writer.buffers,{})

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_cuda_snapshot_is_complete_before_consumer_and_independent(self):
        from sc2shop.gpu.checkpoint_writer import cpu_snapshot
        value=torch.arange(1024*128,device='cuda',dtype=torch.float32).reshape(1024,128)
        expected=value.cpu()
        # The consumer must not race queued device work or the transfer itself.
        torch.cuda._sleep(20_000_000)
        state=dict(worlds=value,model={'weight':value[:7].T},rng=(torch.arange(3),42),
                   moments=[torch.full((5,),i,device='cuda') for i in range(100)])
        snapshot=cpu_snapshot(state)
        torch.testing.assert_close(snapshot['worlds'],expected,rtol=0,atol=0)
        value.zero_()
        for tensor in state['moments']:tensor.zero_()
        torch.cuda.synchronize()
        torch.testing.assert_close(snapshot['worlds'],expected,rtol=0,atol=0)
        torch.testing.assert_close(snapshot['model']['weight'],expected[:7].T,rtol=0,atol=0)
        for i,tensor in enumerate(snapshot['moments']):
            torch.testing.assert_close(tensor,torch.full((5,),i,device='cpu'),rtol=0,atol=0)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'snapshot.pt';write(path,snapshot)
            restored=torch.load(path,weights_only=False)
            torch.testing.assert_close(restored['worlds'],expected,rtol=0,atol=0)
            self.assertEqual(restored['rng'][1],42)

    def test_snapshot_is_independent_and_final_write_is_complete(self):
        ready=threading.Event();release=threading.Event()
        def delayed(path,data):
            ready.set();release.wait();write(path,data)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'latest.pt'
            state=dict(model={'weight':torch.ones(3)},jax_learner={'m':torch.ones(3)*2},worlds=torch.arange(5))
            writer=CheckpointWriter()
            try:
                with patch('sc2shop.gpu.checkpoint_writer.write',delayed):
                    writer.save(path,state);self.assertTrue(ready.wait(5))
                    state['model']['weight'].zero_();state['worlds'].zero_()
                    self.assertFalse(path.exists());release.set();writer.flush()
                saved=torch.load(path,weights_only=False)
                torch.testing.assert_close(saved['model']['weight'],torch.ones(3))
                torch.testing.assert_close(saved['worlds'],torch.arange(5))
                writer.save(path,dict(step=2));writer.flush()
                self.assertEqual(torch.load(path,weights_only=False),dict(step=2))
                self.assertFalse(path.with_suffix('.tmp').exists())
            finally:
                release.set();writer.close()
