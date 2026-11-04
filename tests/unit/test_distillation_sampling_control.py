import json
import math
import runpy
from pathlib import Path

import pytest
import torch

from sc2shop.gpu.distillation_replay import DeviceReplay
from sc2shop.gpu.distillation_sampling_control import SamplingControl, normalize
from sc2shop.rl.monitoring import atomic_json

publish=runpy.run_path(str(Path(__file__).resolve().parents[2]/'scripts/training/distillation_sampling_control.py'))['publish']


def data(start, special=50, total=100, device='cpu'):
    obs=torch.zeros((total,2),device=device)
    obs[:,1]=math.log1p(2)/5
    obs[:special,1]=math.log1p(1)/5
    ids=torch.arange(start,start+total,device=device)
    return obs,ids,ids*7


def replay(device='cpu', special=50):
    value=DeviceReplay(100,mode='fifo')
    value.add(data(0,special,device=device),True)
    value.add(data(100,special,device=device),False)
    return value


@pytest.mark.parametrize('value',[-.1,0,None,float('nan'),float('inf'),True,'2'])
def test_invalid_multiplier(value):
    with pytest.raises(ValueError):normalize(dict(version=1,revision=1,specialist_multiplier=value))


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_live_change_natural_restore_and_distinct_samples(tmp_path,device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    r=replay(device)
    control=SamplingControl(tmp_path,r,{1:'专项'})
    publish(tmp_path,2.,0)
    assert r.specialist_multiplier==1
    control.sync(100)
    obs,ids,labels=r.sample(40)
    assert (ids<100).sum()==24
    assert (torch.expm1(obs[:,1]*5).round()==1).sum()==r.last_sample['specialist_rows']
    assert len(ids.unique())==40 and torch.equal(labels,ids*7)
    assert r.last_sample['specialist_multiplier']==2.
    saved=control.plan
    resumed=SamplingControl(tmp_path,replay(device),{1:'专项'},saved)
    assert resumed.replay.specialist_multiplier==2.
    publish(tmp_path,1.,1);control.sync(200)
    assert r.specialist_multiplier==1
    torch.manual_seed(11);a=r.sample(40)
    untouched=replay(device);torch.manual_seed(11);b=untouched.sample(40)
    assert all(torch.equal(x,y) for x,y in zip(a,b))
    receipt=json.loads((tmp_path/'sampling_control_status.json').read_text())
    assert receipt['applied_revision']==2 and receipt['update']==200


@pytest.mark.parametrize('multiplier,special',[(2.,2),(.5,98),(2.,0),(2.,100)])
def test_sparse_groups_without_duplicates(tmp_path,multiplier,special):
    r=replay(special=special);c=SamplingControl(tmp_path,r,{1:'专项'})
    publish(tmp_path,multiplier);c.sync(1)
    _,ids,_=r.sample(40)
    assert len(ids.unique())==40
    assert max(0,40-2*(100-special)) <= r.last_sample['specialist_rows'] <= min(40,2*special)


def test_bad_publication_keeps_last_applied_and_recovers(tmp_path):
    r=replay();c=SamplingControl(tmp_path,r,{1:'专项'})
    publish(tmp_path,.5);c.sync(1)
    path=tmp_path/'sampling_control.json'
    # Publishers replace the file atomically; an in-place rewrite can keep mtime/size/inode.
    atomic_json(path,dict(version=1,revision=1,specialist_multiplier=.8))
    c.sync(2)
    assert c.error and r.specialist_multiplier==.5
    atomic_json(path,dict(version=1,revision=2,specialist_multiplier=.8))
    c.sync(3)
    assert c.error is None and r.specialist_multiplier==.8
    with pytest.raises(ValueError):publish(tmp_path,.2,expected_revision=0)


def test_unsupported_and_old_runtime_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):publish(tmp_path,.5)
    SamplingControl(tmp_path,object(),{1:'专项'})
    with pytest.raises(ValueError):publish(tmp_path,.5)


def test_saved_plan_restores_without_external_file(tmp_path):
    r=replay();c=SamplingControl(tmp_path,r,{1:'专项'},dict(version=1,revision=7,specialist_multiplier=2.))
    assert r.specialist_multiplier==2. and c.plan['revision']==7


def test_weight_multiplier_changes_empirical_sampling_odds():
    from sc2shop.gpu.distillation_sampling_control import weighted_take
    from sc2shop.gpu.distillation_replay import Recent
    pool=Recent(10000);pool.add(data(0,2000,10000))
    torch.manual_seed(23)
    results=[]
    for multiplier in (1.,2.,.5):
        total=sum(weighted_take(pool,100,multiplier,(1,))[1] for _ in range(100))
        results.append(total/10000)
    # 20% natural mass becomes ~33.3% at 2x, ~11.1% at 0.5x.
    assert abs(results[0]-.2)<.02
    assert abs(results[1]-1/3)<.025
    assert abs(results[2]-1/9)<.02


def test_full_draw_never_duplicates_to_force_a_ratio():
    from sc2shop.gpu.distillation_sampling_control import weighted_take
    r=replay(special=2)
    _,actual,_=weighted_take(r.teacher,100,2.,(1,))
    assert actual==2


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_individual_heroes_override_default_and_restore(tmp_path,device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    r=replay(device);c=SamplingControl(tmp_path,r,{1:'one',2:'two'})
    publish(tmp_path,expected_revision=0,hero_multipliers={'1':2.})
    c.sync(1)
    assert r.specialist_multiplier==1. and r.hero_multipliers=={1:2.}
    _,ids,_=r.sample(40)
    assert len(ids.unique())==40 and (ids<100).sum()==24
    assert r.last_sample['hero_rows']['1']==int(((ids % 100)<50).sum())
    assert r.last_sample['hero_multipliers']=={'1':2.}
    restored=SamplingControl(tmp_path,replay(device),{1:'one',2:'two'},c.plan)
    assert restored.replay.hero_multipliers=={1:2.}
    publish(tmp_path,1.,clear_hero_multipliers=True);c.sync(2)
    assert r.hero_multipliers=={} and r.specialist_multiplier==1.


@pytest.mark.parametrize('value',[0,-1,float('nan'),float('inf'),True,'2'])
def test_invalid_individual_weight(value):
    with pytest.raises(ValueError):normalize(dict(version=1,revision=1,specialist_multiplier=1.,hero_multipliers={'1':value}))


def test_unknown_hero_rejected_without_changing_plan(tmp_path):
    r=replay();c=SamplingControl(tmp_path,r,{1:'one'})
    with pytest.raises(ValueError):publish(tmp_path,hero_multipliers={'2':2.})
    assert c.plan['revision']==0 and r.hero_multipliers=={}


def test_individual_weights_change_only_requested_hero():
    from sc2shop.gpu.distillation_sampling_control import weighted_take
    from sc2shop.gpu.distillation_replay import Recent
    pool=Recent(10000);pool.add(data(0,2000,10000))
    # Hero 2 is also a specialist, but remains at ordinary relative weight 1.
    torch.manual_seed(23)
    total=sum(weighted_take(pool,100,1.,(1,2),{1:2.})[0][1].lt(2000).sum().item() for _ in range(100))
    assert abs(total/10000-1/3)<.025
