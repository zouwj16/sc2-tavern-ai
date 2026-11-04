import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch


class JukeboxTierGateTest(unittest.TestCase):
    def test_map_refresh_installs_gate_in_legacy_and_entity_paths(self):
        from scripts.map_policy.entity.skill_masks import install
        from scripts.map_policy.v4.adapters.source import function_body
        root=Path(__file__).resolve().parents[1]/'scripts/map_policy'
        source='\n'.join((root/p).read_text('utf8') for p in
            ('v4/adapters/heroes.galaxy.in','entity/native_actions.galaxy.in'))
        installed=install(source)
        for name in ('N4HeroAvailable','N5HeroAvailable'):
            body=function_body(installed,name)[2]
            self.assertIn('if(hero==40 && gv_e78EA9E5AEB6E79A84E98592E9A686E7AD89E7BAA7[player]<2)',body)
        self.assertEqual(install(installed),installed)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA mask parity on training server')
    def test_cuda_and_native_skill_mask_for_each_tier_and_used_state(self):
        from sc2shop.gpu.runtime import DeviceStorage
        from sc2shop.gpu.diagnostics import Inspector
        from sc2shop.gpu.pending_rewards import ENCODING
        from sc2shop.native.environment import NativeEconomy
        from sc2shop.native.state import Action
        cases=[(tier,used) for tier in range(1,7) for used in (0,1)]
        with tempfile.TemporaryDirectory() as temp:
            env=DeviceStorage(len(cases),temp,unit_encoding=ENCODING)
            env.reset(torch.arange(len(cases),device='cuda',dtype=torch.int64),
                torch.full((len(cases),),40,device='cuda',dtype=torch.int32),
                torch.full((len(cases),),8190,device='cuda',dtype=torch.int32))
            inspector=Inspector(env,temp);worlds=env.state.cpu().numpy().copy();layout=inspector.layout['World']
            for row,(tier,used) in enumerate(cases):
                np.frombuffer(worlds[row],np.float32,1,layout['player']+env.metadata.players['gv_玩家的酒馆等级']*4)[0]=tier
                np.frombuffer(worlds[row],np.int32,1,layout['hero_state']+env.metadata.hero_fields['used']*4)[0]=used
            env.state.copy_(torch.from_numpy(worlds).cuda());mask=env.observe()[3].cpu().numpy()
            native=NativeEconomy(hero='休伯利安点唱机');native.reset(0)
            for row,(tier,used) in enumerate(cases):
                native.state.player['gv_玩家的酒馆等级']=tier;native.state.hero_state['used']=used
                expected=tier>=2 and not used
                self.assertEqual(bool(mask[row,64]),expected,(tier,used))
                self.assertEqual(Action('hero_skill') in native.legal_actions(),expected,(tier,used))


if __name__=='__main__':unittest.main()
