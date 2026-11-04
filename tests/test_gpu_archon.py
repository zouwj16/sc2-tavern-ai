"""Batched Archon transitions and independent, append-only hero embedding."""
import itertools
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch


class ArchonCudaTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_batched_transitions(self):
        from sc2shop.gpu.runtime import DeviceStorage
        from sc2shop.gpu.diagnostics import Inspector, action_id
        from sc2shop.native.state import Action
        from sc2shop.rl.native_environment import NativeTrainingEnv
        cases=list(itertools.product([(a,b) for a in range(4) for b in range(4) if a!=b],
                                     [(1,2),(2,1),(3,4),(4,3),(6,7),(7,6)], [False,True]))
        with tempfile.TemporaryDirectory() as temp:
            env=DeviceStorage(len(cases),Path(temp),unit_encoding='rich-countdense-menu-roles')
            env.reset(torch.arange(len(cases),device='cuda'),
                      torch.full((len(cases),),49,device='cuda',dtype=torch.int32),
                      torch.full((len(cases),),8190,device='cuda',dtype=torch.int32))
            inspector=Inspector(env,temp);W=inspector.layout['World'];D=inspector.layout['Card']
            worlds=env.state.cpu().numpy().copy()
            for row,((r1,r2),(a,b),cap) in enumerate(cases):
                def put(offset,values,dtype=np.int32):
                    x=np.asarray(values,dtype=dtype).reshape(-1)
                    worlds[row,offset:offset+x.nbytes]=x.view(np.uint8)
                worlds[row,W['board']:W['board']+8*D['size']]=0
                for slot,race,template,unit,n in [(a,r1,1,'Marine',199 if cap else 2),(b,r2,23,'Zergling',5)]:
                    off=W['board']+slot*D['size']
                    for field,value in dict(present=1,template_id=template,display_template=template,tier=1,
                            race=race,location=slot,instance_id=slot,unit_count=n,role_count=2,
                            dark_container=1,upgrade_count=1).items():put(off+D[field],value)
                    put(off+D['units'],[env.metadata.units[unit]]*n,np.uint16)
                    put(off+D['roles'],[template,0,0,0,0,0,template,0,0,0,0,0])
                    put(off+D['upgrades'],17 if slot==a else 21)
                    put(off+D['custom']+21*4,3 if slot==a else 5)
            env.state.copy_(torch.from_numpy(worlds).cuda())
            native=NativeTrainingEnv(hero='执政官');native.reset(1)
            actual_native=NativeTrainingEnv(hero='执政官');actual_native.reset(1)
            for stage in range(3):
                before=env.state.cpu().numpy().copy();mask=env.observe()[3].cpu().numpy()
                actions=[];expected=[]
                for i,(_, (a,b),_) in enumerate(cases):
                    inspector.load(before[i],native)
                    self.assertEqual(set(np.flatnonzero(mask[i])),{action_id(x) for x in native.legal_actions()})
                    action=Action('hero_skill') if stage==0 else Action('position',a if stage==1 else b)
                    native.step(action);actions.append(action_id(action))
                    expected.append((native.state.hero_state.copy(),self.signature(native.state.board)))
                env.step(torch.tensor(actions,device='cuda',dtype=torch.int64),autoreset=False)
                after=env.state.cpu().numpy()
                for i,wanted in enumerate(expected):
                    inspector.load(after[i],actual_native)
                    self.assertEqual((actual_native.state.hero_state,self.signature(actual_native.state.board)),wanted)
            self.assertTrue(all(not x[64] for x in env.observe()[3].cpu().numpy()))

    @staticmethod
    def signature(board):
        return [None if c is None else (c.template_id,c.location,c.tier,c.race,c.identity,c.gold,
            c.rules,tuple(u.type for u in c.units),tuple(c.upgrades),c.custom2,c.custom3,c.custom4,
            c.dark_container,c.unit_type3) for c in board]


if __name__=='__main__':unittest.main()
