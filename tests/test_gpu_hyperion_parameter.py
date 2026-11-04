"""Cross-card CUDA/native threshold parity; scoring does not change game state."""
import ctypes as C
from pathlib import Path
import subprocess
import tempfile
import unittest
import numpy as np
import torch


@unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
class HyperionCudaTest(unittest.TestCase):
    def test_thresholds_split_cards_mixed_army_and_hot_application(self):
        from sc2shop.gpu.runtime import DeviceStorage,StaticTables
        from sc2shop.gpu.diagnostics import Inspector
        from sc2shop.native.live_rules import empty_plan,normalize,effective
        from sc2shop.native.rules import load_rules
        from sc2shop.rl.live_environment import LiveTrainingEnv
        cases=[(1,0,0),(2,0,0),(3,0,0),(4,0,0),(8,0,0),(2,2,0),(1,2,5),(0,0,5)]
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp)
            env=DeviceStorage(len(cases),directory,reward_parameters={'hyperion_full_count':2})
            env.reset(torch.arange(len(cases),device='cuda'),torch.ones(len(cases),device='cuda',dtype=torch.int32),
                      torch.full((len(cases),),8190,device='cuda',dtype=torch.int32))
            inspector=Inspector(env,directory);W=inspector.layout['World'];D=inspector.layout['Card']
            worlds=env.state.cpu().numpy().copy()
            for row,(first,last,marines) in enumerate(cases):
                def put(offset,values,dtype=np.int32):
                    a=np.asarray(values,dtype=dtype).reshape(-1);worlds[row,offset:offset+a.nbytes]=a.view(np.uint8)
                put(W['hero'],0);worlds[row,W['board']:W['board']+8*D['size']]=0
                for slot,count,unit in [(1,first,'SJHyperion'),(7,last,'SJHyperion'),(4,marines,'Marine')]:
                    if not count:continue
                    offset=W['board']+slot*D['size']
                    for key,value in dict(present=1,template_id=2,display_template=2,tier=1,race=0,unit_count=count).items():put(offset+D[key],value)
                    put(offset+D['units'],[env.metadata.units[unit]]*count,np.uint16)
            env.state.copy_(torch.from_numpy(worlds).cuda())
            source=Path(__file__).resolve().parents[1]/'sc2shop/gpu'
            cu=directory/'score_cases.cu';so=directory/'scores.so'
            cu.write_text('''#include "engine.cuh"
#include "scoring.cuh"
using namespace tavern;
__global__ void scores(World* w,StaticTables t,float* out,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=Engine{w[i],t}.score();}
extern "C" void run(void* w,StaticTables* t,float* out,int n,void* stream){scores<<<1,128,0,(cudaStream_t)stream>>>((World*)w,*t,out,n);}
''')
            subprocess.run(['/usr/local/cuda/bin/nvcc','-O3','--use_fast_math','-std=c++17','-arch=sm_120','-shared','-Xcompiler','-fPIC','-I',str(source),'-I',str(directory),str(cu),'-o',str(so)],check=True)
            lib=C.CDLL(str(so));lib.run.argtypes=[C.c_void_p,C.POINTER(StaticTables),C.c_void_p,C.c_int,C.c_void_p]
            before=env.state.clone();observations=tuple(x.clone() for x in env.observe());rng=torch.cuda.get_rng_state().clone()
            def score():
                output=torch.empty(len(cases),device='cuda');lib.run(env.state.data_ptr(),C.byref(env.arguments),output.data_ptr(),len(cases),env.stream());return output.cpu().numpy()
            actual={}
            previous=dict(round_score_weights=[1/15]*15,live_rules_effective=dict(reward_parameters={'hyperion_full_count':2},reward_values={},buff_coefficients={},pool_copies={}))
            for threshold in (2,3):
                if threshold==3:
                    changed=dict(previous,live_rules_effective=dict(previous['live_rules_effective'],reward_parameters={'hyperion_full_count':3}))
                    env.apply_rules(changed,previous)
                plan=empty_plan();plan['permanent']['reward_parameters']['hyperion_full_count']=threshold
                live,_=effective(normalize(plan,load_rules()),0,load_rules())
                native=LiveTrainingEnv(live_rules_effective=live,power_scoring_v7=True,power_auras_v8=True);native.reset(17)
                expected=np.array([inspector.load(row,native).power() for row in worlds]);actual[threshold]=score()
                np.testing.assert_allclose(actual[threshold],expected,rtol=2e-5,atol=.03)
            self.assertAlmostEqual(float(actual[2][2]/actual[3][2]),2.5/3,places=5)
            self.assertAlmostEqual(float(actual[2][5]/actual[3][5]),3/3.5,places=5)
            self.assertEqual(actual[2][-1],actual[3][-1])
            after=env.state.cpu().numpy();original=before.cpu().numpy()
            after[:,W['potential']:W['potential']+4]=original[:,W['potential']:W['potential']+4]
            np.testing.assert_array_equal(after,original);self.assertTrue(torch.equal(rng,torch.cuda.get_rng_state()))
            for a,b in zip(observations,env.observe()):self.assertTrue(torch.equal(a,b))


if __name__=='__main__':unittest.main()
