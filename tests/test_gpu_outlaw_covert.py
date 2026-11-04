"""Covert Ops handles disabled fused missions and every active outlaw stage."""
import tempfile
import unittest
from pathlib import Path
from collections import Counter
import numpy as np
import torch


class OutlawCovertCuda(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_disabled_and_active_stages_match_native(self):
        from sc2shop.gpu.runtime import DeviceStorage
        from sc2shop.gpu.diagnostics import Inspector
        from sc2shop.rl.native_environment import NativeTrainingEnv
        from sc2shop.native.auxiliary import deploy
        with tempfile.TemporaryDirectory(prefix='outlaw-covert-') as folder:
            device=DeviceStorage(8,Path(folder),freeze_end=False)
            device.reset(torch.arange(8,device='cuda'),torch.full((8,),52,device='cuda',dtype=torch.int32),
                         torch.full((8,),8190,device='cuda',dtype=torch.int32))
            ins=Inspector(device,folder);W=ins.layout['World'];C=ins.layout['Card']
            worlds=device.state.cpu().numpy()
            for stage in range(8):
                row=worlds[stage].view(np.int32);base=(W['board']+C['size'])//4
                row[base+C['custom']//4+24]=stage
                row[W['selection']//4:W['selection']//4+11]=[1,0,1,0,0,0,0,0,0,159,-1]
                if stage==0:
                    row[base+C['flags']//4]|=1;row[base+C['identity']//4]=8
            native=NativeTrainingEnv(hero='泰凯斯',freeze_end_turn=False);native.reset(17)
            def signature(card):return card.custom,card.custom5,card.tier,Counter(u.type for u in card.units)
            expected=[]
            for row in worlds:
                ins.load(row,native);deploy(native,159,1);expected.append(signature(native.state.board[1]))
            self.assertEqual(expected[0][0],[0]*21)
            self.assertEqual(expected[0][1],0)
            device.state.copy_(torch.as_tensor(worlds,device='cuda'))
            device.step(torch.full((8,),34,device='cuda',dtype=torch.int64),autoreset=False)
            for stage,row in enumerate(device.state.cpu().numpy()):
                ins.load(row,native);self.assertEqual(signature(native.state.board[1]),expected[stage])


if __name__=='__main__':unittest.main()
