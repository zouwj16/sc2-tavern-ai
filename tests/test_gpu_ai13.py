"""Directed CUDA/native transitions for the changed AI+13 cards."""
import tempfile
import unittest
from pathlib import Path
from collections import Counter
import numpy as np
import torch


class AI13Cuda(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_changed_cards_and_heroes(self):
        from sc2shop.gpu.runtime import DeviceStorage
        from sc2shop.gpu.diagnostics import Inspector, action_id
        from sc2shop.gpu.hero_memories import ENCODING
        from sc2shop.rl.native_environment import NativeTrainingEnv
        from sc2shop.native.state import Action
        with tempfile.TemporaryDirectory(prefix='ai13-cuda-') as tmp:
            device=DeviceStorage(8,Path(tmp),unit_encoding=ENCODING,freeze_end=False)
            device.reset(torch.arange(8,device='cuda'),torch.tensor([0,0,0,0,0,0,11,36],device='cuda',dtype=torch.int32),torch.full((8,),8190,device='cuda',dtype=torch.int32))
            inspector=Inspector(device,Path(tmp));W=inspector.layout['World'];C=inspector.layout['Card']
            worlds=device.state.cpu().numpy()
            def put(row,offset,values,dtype=np.int32):
                np.frombuffer(worlds[row],dtype,count=len(values),offset=offset)[:]=values
            def card(row,slot,template,units,gold=False,upgrades=()):
                offset=W['board']+slot*C['size'];worlds[row,offset:offset+C['size']]=0
                fields=device.metadata.arrays['templates'][template]
                values=dict(present=1,template_id=template,display_template=template,tier=int(fields[1]),race=int(fields[2]),identity=int(fields[3]),subtype=int(fields[4]),instance_id=slot,location=slot,flags=int(fields[6])|int(gold),unit_count=len(units),upgrade_count=len(upgrades),role_count=1)
                for key,value in values.items():put(row,offset+C[key],[value])
                put(row,offset+C['units'],[device.metadata.units[u] for u in units],np.uint16)
                put(row,offset+C['roles'],[template,0,0,0,0,0])
                put(row,offset+C['upgrades'],upgrades)
            card(0,1,34,[],gold=True);card(0,2,2,['Marine','WarHound','Thor','RaynorCommando']);card(0,3,23,[])
            card(1,1,60,['Pylon']*12);card(1,2,2,['Marine']*6)
            card(2,1,41,['Ultralisk2']*3,gold=True)
            for slot in range(2,7):card(2,slot,23,[])
            card(2,7,2,['Thor']*3)
            card(3,1,40,['Brutalisk2']);card(3,2,23,['Marine']*4)
            card(3,3,23,[]);card(3,4,23,[])
            card(4,1,92,[]);card(4,2,42,['Ultralisk2'])
            card(5,1,94,['MarineWarfield2'])
            card(6,1,2,['Marine']);card(6,2,2,['Marine'],upgrades=(5,))
            put(6,W['hero_state']+4*device.metadata.hero_fields['forge_points'],[998])
            card(7,1,2,['Marine','VikingFighter'],upgrades=(5,))
            device.state.copy_(torch.as_tensor(worlds,device='cuda'))
            native=NativeTrainingEnv(freeze_end_turn=False,power_scoring_v7=True,power_auras_v8=True)
            native.reset(17)
            actions=[Action('sell',1),Action('end_turn'),Action('end_turn'),Action('end_turn'),Action('sell',2),Action('end_turn'),Action('sell',1),Action('end_turn')]
            def signature(state):
                return [(c.template_id,c.gold,c.custom6,Counter((u.type,u.phantom) for u in c.units)) if c else None for c in state.board]
            expected=[]
            for row,action in enumerate(actions):
                inspector.load(worlds[row],native)
                assert action in native.legal_actions()
                native.step(action)
                expected.append((signature(native.state),native.state.hero_state['forge_points'],native.power()))
            device.step(torch.tensor([action_id(a) for a in actions],device='cuda'))
            after=device.state.cpu().numpy()
            for row in range(8):
                inspector.load(after[row],native)
                assert (signature(native.state),native.state.hero_state['forge_points'])==expected[row][:2],row
                np.testing.assert_allclose(device.metrics[row,1].item(),expected[row][2],rtol=2e-5,atol=.2,err_msg=str(row))
                assert set(np.flatnonzero(device.observe()[3][row].cpu().numpy()))=={action_id(a) for a in native.legal_actions()},row
            # Complete the new sale target through the public position action.
            actions=[Action('position',2)]+[Action('end_turn')]*7
            inspector.load(after[0],native);native.step(actions[0]);expected=signature(native.state)
            device.step(torch.tensor([action_id(a) for a in actions],device='cuda'))
            inspector.load(device.state[0].cpu().numpy(),native)
            assert signature(native.state)==expected
            assert native.state.target is None
