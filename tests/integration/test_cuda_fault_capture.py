"""Run only on an explicitly leased GPU. The illegal access is confined to a child process."""
import ctypes as C
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest


def poison_worker(folder):
    import torch
    from sc2shop.gpu.fault_recorder import FaultRecorder
    torch.set_num_threads(1)
    directory=Path(folder)
    source=directory/'invalid.cu'
    source.write_text('#include <cuda_runtime.h>\n__global__ void bad(){*((volatile int*)0)=1;}\nextern "C" void crash(void* s){bad<<<1,1,0,(cudaStream_t)s>>>();}\n')
    library=directory/'invalid.so'
    subprocess.run(['/usr/local/cuda/bin/nvcc','-shared','-Xcompiler','-fPIC','-arch=sm_120',str(source),'-o',str(library)],check=True)
    recorder=FaultRecorder(directory,'sync')
    recorder.begin(7,entropy=.03)
    recorder.capture(dict(worlds=torch.arange(32,device='cuda'),updates=7,
        model={'weight':torch.ones(3,device='cuda')},torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()))
    recorder.record_action(torch.tensor([3,1],device='cuda'),0,4)
    native=C.CDLL(str(library));native.crash.argtypes=[C.c_void_p]
    try:
        with recorder.operation('env.advance',rollout_step=0):
            native.crash(C.c_void_p(torch.cuda.current_stream().cuda_stream))
    except RuntimeError as error:
        report=recorder.fail(error)
        print(json.dumps(dict(caught=True,saved=report['checkpoint'],operation=report['operation'])),flush=True)
        # A poisoned CUDA process must terminate. Do not ask tensor destructors
        # to clean up that CUDA context after the CPU artifact is durable.
        os._exit(23)
    raise AssertionError('Expected illegal-address failure')


@unittest.skipUnless(os.environ.get('SC2_RUN_GPU_TESTS')=='1','requires an explicitly leased CUDA GPU')
class CudaFaultCaptureTest(unittest.TestCase):
    def test_illegal_address_still_publishes_cpu_state_and_action_prefix(self):
        import torch
        with tempfile.TemporaryDirectory() as folder:
            result=subprocess.run([sys.executable,str(Path(__file__).resolve()),'_poison',folder],capture_output=True,text=True,timeout=90)
            self.assertEqual(result.returncode,23,result.stdout+'\n'+result.stderr)
            report=json.loads((Path(folder)/'cuda_faults/latest.json').read_text())
            self.assertIn('illegal',report['error'].lower())
            saved=torch.load(report['checkpoint'],map_location='cpu',weights_only=False)
            torch.testing.assert_close(saved['worlds'],torch.arange(32))
            torch.testing.assert_close(saved['fault_replay']['actions'],torch.tensor([[3,1]]))
            self.assertEqual(report['operation'],'env.advance')
            self.assertEqual(report['root_cause'],'unconfirmed')

    def test_two_cpu_slots_are_reused_and_capture_does_not_consume_rng(self):
        import torch
        from sc2shop.gpu.fault_recorder import FaultRecorder
        with tempfile.TemporaryDirectory() as folder:
            recorder=FaultRecorder(folder)
            value=torch.zeros((32768,39392),device='cuda',dtype=torch.uint8)
            rng=torch.cuda.get_rng_state().clone();addresses=[None,None];seconds=[]
            for i in range(6):
                value.fill_(i);recorder.begin(i)
                started=time.perf_counter();recorder.capture(dict(worlds=value,updates=i))
                seconds.append(time.perf_counter()-started)
                slot=1-recorder.slot;address=recorder.boundary['worlds'].data_ptr()
                if addresses[slot] is None:addresses[slot]=address
                else:self.assertEqual(addresses[slot],address)
            self.assertNotEqual(*addresses)
            self.assertTrue(torch.equal(torch.cuda.get_rng_state(),rng))
            self.assertEqual(int(recorder.boundary['worlds'][0,0]),5)
            print(json.dumps(dict(world_bytes=value.numel(),hot_capture_seconds=seconds[2:],slots=2)),flush=True)
            recorder.close()


if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    if len(sys.argv)>1 and sys.argv[1]=='_poison':sys.exit(poison_worker(sys.argv[2]))
    unittest.main()
