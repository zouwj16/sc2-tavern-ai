"""Directed CUDA/native transition, observation, reward and high-bit hero scope."""
from pathlib import Path
import tempfile
import numpy as np
import unittest
import torch


@unittest.skip('扎加拉 (Zagara) has a reserved ID but is not enabled yet')
def test_cuda_zagara():
    with tempfile.TemporaryDirectory(prefix='zagara-cuda-') as tmp:
        run_cuda(Path(tmp))


def run_cuda(tmp):
    from sc2shop.gpu.runtime import DeviceStorage
    from sc2shop.gpu.diagnostics import Inspector,action_id
    from sc2shop.gpu.hero_memories import ENCODING,BASE,rows
    from sc2shop.gpu.hero_scope import hero_mask
    from sc2shop.rl.native_environment import NativeTrainingEnv
    from sc2shop.native.state import Action
    cases=['five','six','seven','ties','egg','gold','sacrifice','dark','fusion','empty-units']
    records=[]
    for shaping in (False,True):
        device=DeviceStorage(len(cases),tmp,unit_encoding=ENCODING,freeze_end=False,shaping=shaping,
                             hero_mask=hero_mask({'hero':'扎加拉'}))
        device.reset(torch.arange(len(cases),device='cuda'),torch.full((len(cases),),64,device='cuda',dtype=torch.int32),
                     torch.full((len(cases),),8190,device='cuda',dtype=torch.int32))
        ins=Inspector(device,tmp);W=ins.layout['World'];C=ins.layout['Card']
        worlds=device.state.cpu().numpy().copy()
        for row,name in enumerate(cases):
            # Hold the shop fixed across the boundary: Python and CUDA use
            # different RNGs, so a fresh deal is not a matched counterfactual.
            np.frombuffer(worlds[row],np.float32)[W['player']//4+device.metadata.players['gv_陈列商品被锁定']]=1
            for slot in range(1,1+(5 if name=='five' else 7 if name=='seven' else 6)):
                offset=W['board']+slot*C['size'];values=np.frombuffer(worlds[row],np.int32)
                fields=dict(present=1,template_id=2,display_template=2,tier=1,race=0,identity=0,
                            instance_id=slot,location=slot,unit_count=slot,role_count=0)
                if name in ('ties','empty-units'):fields['unit_count']=1 if name=='ties' else 0
                if name=='egg' and slot==1:fields.update(template_id=-1,behavior=2,unit_count=0)
                if name=='gold' and slot==6:fields['flags']=1
                if name=='dark' and slot==2:fields['dark_container']=1
                if name=='fusion' and slot==6:fields['role_count']=2
                for key,value in fields.items():values[(offset+C[key])//4]=value
                np.frombuffer(worlds[row],np.uint16,count=slot,offset=offset+C['units'])[:]=device.metadata.units['Marine']
                if name=='fusion' and slot==6:
                    roles=np.frombuffer(worlds[row],np.int32,count=12,offset=offset+C['roles']);roles[0]=2;roles[6]=2
            if name=='sacrifice':
                index=device.metadata.positions['gv_献祭卡牌额外资源']
                np.frombuffer(worlds[row],np.float32)[(W['positions']+index*4)//4+2]=10000
        device.state.copy_(torch.as_tensor(worlds,device='cuda'));device.rebase_reward()
        before_mask=device.observe()[3].cpu().numpy()
        natives=[];expected_rewards=[]
        for row in range(len(cases)):
            native=NativeTrainingEnv(hero='扎加拉',freeze_end_turn=False,shaping=shaping,power_scoring_v7=True,power_auras_v8=True,round_score_weights=[1/15]*15)
            native.reset(0);ins.load(worlds[row],native)
            assert set(np.flatnonzero(before_mask[row]))=={action_id(a) for a in native.legal_actions()}
            assert not before_mask[row,64]
            expected_rewards.append(native.step(Action('end_turn'))[1]);natives.append(native)
        device.step(torch.zeros(len(cases),device='cuda',dtype=torch.int64),autoreset=False)
        np.testing.assert_allclose(device.rewards.cpu().numpy(),expected_rewards,rtol=3e-5,atol=2e-5)
        after=device.state.cpu().numpy();obs=device.observe();mask=obs[3].cpu().numpy();templates=obs[1].cpu().numpy()
        for row,native in enumerate(natives):
            actual=NativeTrainingEnv(hero='扎加拉',freeze_end_turn=False,power_scoring_v7=True,power_auras_v8=True)
            actual.reset(0);ins.load(after[row],actual)
            assert [bool(c) for c in actual.state.board]==[bool(c) for c in native.state.board],cases[row]
            for a,b in zip(actual.state.board,native.state.board):
                if a:assert (a.units,a.custom2)==(b.units,b.custom2),(cases[row],a,b)
            assert actual.state.player['gv_玩家的晶体矿数']==native.state.player['gv_玩家的晶体矿数']
            assert actual.pool.remaining==native.pool.remaining
            assert set(np.flatnonzero(mask[row]))=={action_id(a) for a in native.legal_actions()}
            np.testing.assert_array_equal(templates[row,BASE:],rows(native.state,device.metadata))
            np.testing.assert_allclose(device.metrics[row,1].item(),native.power(),rtol=3e-5,atol=.01)
        # Cross the terminal boundary with automatic resets: bit 63 must select
        # hero 64, rather than overflowing a shift or aliasing an old hero.
        for _ in range(15):device.step(torch.zeros(len(cases),device='cuda',dtype=torch.int64),autoreset=True)
        for world in device.state.cpu().numpy():assert np.frombuffer(world,np.int32)[W['hero']//4]==64
        device.check_vocabulary()
        records.append(dict(shaping=shaping,cases=len(cases),transition_reward_observation_mask_pool=True,autoreset_high_bit=True))
    # Also exercise the full 64-bit mask fast path, including its top bit.
    all_heroes=DeviceStorage(1024,tmp,unit_encoding=ENCODING,freeze_end=False)
    all_heroes.reset(torch.arange(1024,device='cuda'),torch.full((1024,),64,device='cuda',dtype=torch.int32),
                     torch.full((1024,),8190,device='cuda',dtype=torch.int32))
    worlds=all_heroes.state.cpu().numpy().copy()
    for world in worlds:np.frombuffer(world,np.int32)[W['round']//4]=15
    all_heroes.state.copy_(torch.as_tensor(worlds,device='cuda'))
    all_heroes.step(torch.zeros(1024,device='cuda',dtype=torch.int64),autoreset=True)
    selected=[int(np.frombuffer(world,np.int32)[W['hero']//4]) for world in all_heroes.state.cpu().numpy()]
    assert set(selected)==set(range(1,65)),set(selected)
    all_heroes.check_vocabulary()
    records.append(dict(full_mask_resets=1024,selected_heroes=sorted(set(selected))))
    return records
