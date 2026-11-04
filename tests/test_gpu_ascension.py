"""CUDA/native score parity and reward-only potential rebasing on saved worlds."""
import ctypes as C
import itertools
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import unittest
import torch


def check_batched_scores_and_rebase_preserve_worlds_observations_rng():
    from sc2shop.gpu.runtime import DeviceStorage,StaticTables
    from sc2shop.gpu.diagnostics import Inspector
    from sc2shop.rl.live_environment import LiveTrainingEnv
    cases=list(itertools.product([-1,0,1,7,8,16],
        [('Marine',),('Zealot',),('Medivac',),('Marine','Zealot','Medivac'),('KerriganGhostLab',)],
        [(),(31,),(28,),(28,31),(2,),(7,22,28,31)], [1,11,13,18,20]))
    with tempfile.TemporaryDirectory() as temp:
        directory=Path(temp);env=DeviceStorage(len(cases),directory,unit_encoding='rich-countdense-menu-roles')
        env.reset(torch.arange(len(cases),device='cuda'),torch.ones(len(cases),device='cuda',dtype=torch.int32),
                  torch.full((len(cases),),8190,device='cuda',dtype=torch.int32))
        inspector=Inspector(env,directory);W=inspector.layout['World'];D=inspector.layout['Card']
        worlds=env.state.cpu().numpy().copy()
        for row,(dark,kinds,upgrades,hero) in enumerate(cases):
            def put(offset,values,dtype=np.int32):
                a=np.asarray(values,dtype=dtype).reshape(-1);worlds[row,offset:offset+a.nbytes]=a.view(np.uint8)
            put(W['hero'],hero)
            worlds[row,W['board']:W['board']+8*D['size']]=0
            offset=W['board']+D['size']
            for field,value in dict(present=1,template_id=2,display_template=2,tier=1,race=0,unit_count=len(kinds)*10,upgrade_count=len(upgrades)).items():put(offset+D[field],value)
            put(offset+D['units'],[env.metadata.units[k] for k in kinds]*10,np.uint16)
            put(offset+D['upgrades'],upgrades)
            put(offset+D['custom']+21*4,dark)
            put(W['potential'],12345.,np.float32)
        env.state.copy_(torch.from_numpy(worlds).cuda())
        native=LiveTrainingEnv(power_scoring_v7=True,power_auras_v8=True,hero='雷诺');native.reset(17)
        expected=np.array([inspector.load(row,native).power() for row in worlds])
        source=Path(__file__).resolve().parents[1]/'sc2shop/gpu'
        cu=directory/'score_cases.cu';so=directory/'scores.so'
        cu.write_text('''#include "engine.cuh"
#include "scoring.cuh"
using namespace tavern;
__global__ void scores(World* w,StaticTables t,float* out,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=Engine{w[i],t}.score();}
extern "C" void run(void* w,StaticTables* t,float* out,int n,void* stream){scores<<<(n+127)/128,128,0,(cudaStream_t)stream>>>((World*)w,*t,out,n);}
''')
        subprocess.run(['/usr/local/cuda/bin/nvcc','-O3','--use_fast_math','-std=c++17','-arch=sm_120','-shared','-Xcompiler','-fPIC','-I',str(source),'-I',str(directory),str(cu),'-o',str(so)],check=True)
        lib=C.CDLL(str(so));lib.run.argtypes=[C.c_void_p,C.POINTER(StaticTables),C.c_void_p,C.c_int,C.c_void_p]
        output=torch.empty(len(cases),device='cuda');lib.run(env.state.data_ptr(),C.byref(env.arguments),output.data_ptr(),len(cases),env.stream())
        actual=output.cpu().numpy();np.testing.assert_allclose(actual,expected,rtol=2e-5,atol=.03)
        before=tuple(x.clone() for x in env.observe());rng=torch.cuda.get_rng_state().clone()
        env.rebase_reward();after=env.state.cpu().numpy()
        potential=W['potential'];assert np.any(after[:,potential:potential+4]!=worlds[:,potential:potential+4])
        after[:,potential:potential+4]=worlds[:,potential:potential+4]
        np.testing.assert_array_equal(after,worlds)
        assert torch.equal(rng,torch.cuda.get_rng_state())
        for a,b in zip(before,env.observe()):assert torch.equal(a,b)


class AscensionCudaTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_scores_and_state_preservation(self):
        check_batched_scores_and_rebase_preserve_worlds_observations_rng()


if __name__=='__main__':unittest.main()
