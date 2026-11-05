"""Check all fifteen CUDA floors, public-power scoring, and hot disable."""
import copy
import numpy as np
import unittest
from unittest.mock import patch
import torch


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
def test_all_round_live_rules_and_reward_only(tmp_path):
    from sc2shop.gpu.runtime import DeviceStorage
    from sc2shop.gpu.diagnostics import Inspector, action_id, FIELDS
    from sc2shop.native.state import Action
    base = DeviceStorage(3,tmp_path/'base',freeze_end=False,shaping=False,
                         round_score_weights=[.32]*16)
    changed = DeviceStorage(3,tmp_path/'base',freeze_end=False,shaping=False,
                            round_score_weights=[.32]*16)
    seeds=torch.tensor([100,200,300],device='cuda',dtype=torch.int64)
    heroes=torch.full((3,),49,device='cuda',dtype=torch.int32)
    packs=torch.full((3,),8190,device='cuda',dtype=torch.int32)
    base.reset(seeds,heroes,packs);changed.reset(seeds,heroes,packs)
    with patch.dict(FIELDS, World=FIELDS['World']+['last_public_score']):
        inspector=Inspector(base,tmp_path/'base')
    layout=inspector.layout['World'];card=inspector.layout['Card']
    worlds=base.state.cpu().numpy().copy()
    for row in worlds:
        row[layout['board']:layout['board']+8*card['size']]=0
        offset=layout['board']+card['size']
        for field,value in dict(present=1,template_id=1,display_template=1,tier=1,
                                race=1,location=1,instance_id=1,unit_count=10).items():
            row[offset+card[field]:offset+card[field]+4]=np.array([value],np.int32).view(np.uint8)
        row[offset+card['units']:offset+card['units']+20]=np.full(10,base.metadata.units['Marine'],np.uint16).view(np.uint8)
    for env in (base,changed):
        env.state.copy_(torch.from_numpy(worlds).cuda())
        env.tables['public_values']=env.tables['reward_values'].clone()
        env.arguments.public_values=env.tables['public_values'].data_ptr()
        env.tables['reward_values'].mul_(3)
    prior=dict(round_score_weights=[.32]*16,live_rules_effective=dict(
        reward_parameters={},reward_values={},buff_coefficients={},pool_copies={}))
    new=copy.deepcopy(prior)
    new['live_rules_effective']['reward_parameters']={f'round{r}_power_floor':7000+100*r for r in range(1,17)}
    new['live_rules_effective']['reward_parameters']['power_floor_penalty_coefficient']=10
    before=changed.state.clone()
    changed.apply_rules(new,prior)
    assert list(changed.rules.floor) == [7000+100*r for r in range(1,17)]
    assert torch.equal(before,changed.state)
    actions=torch.full((3,),action_id(Action('end_turn')),device='cuda',dtype=torch.int64)
    seen=set()
    for _ in range(100):
        old=base.state[:,layout['round']:layout['round']+4].cpu().numpy().copy().view(np.int32).reshape(-1)
        base.step(actions,autoreset=False);changed.step(actions,autoreset=False)
        assert torch.equal(base.state,changed.state)
        round_number=int(old[0])
        assert np.all(old==round_number)
        if round_number not in seen:
            scores=base.state[:,layout['last_public_score']:layout['last_public_score']+4].cpu().numpy().copy().view(np.float32).reshape(-1)
            training=base.state[:,layout['round_scores']+round_number*4:layout['round_scores']+(round_number+1)*4].cpu().numpy().copy().view(np.float32).reshape(-1)
            assert (training>scores).all()
            expected=10*np.maximum(0,7000+100*round_number-scores)*.32/10000
            np.testing.assert_allclose((base.rewards-changed.rewards).cpu().numpy(),expected,rtol=1e-5,atol=1e-6)
            assert (expected>0).all();seen.add(round_number)
        else:
            torch.testing.assert_close(base.rewards,changed.rewards)
        if base.dones.all():break
    assert seen == set(range(1,17))
    before=changed.state.clone()
    changed.apply_rules(prior,new)
    assert list(changed.rules.floor) == [0]*16
    assert torch.equal(before,changed.state)
    base.reset(seeds,heroes,packs);changed.reset(seeds,heroes,packs)
    for _ in range(100):
        base.step(actions,autoreset=False);changed.step(actions,autoreset=False)
        assert torch.equal(base.state,changed.state)
        torch.testing.assert_close(base.rewards,changed.rewards)
        if base.dones.all():break
    assert bool(base.dones.all())
