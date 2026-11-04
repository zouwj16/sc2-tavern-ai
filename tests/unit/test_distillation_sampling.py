import torch

from sc2shop.gpu.distillation_sampling import DecisionReplay, phase_counts


def decisions(start=0, per_group=120):
    n=per_group*6
    ids=torch.arange(start,start+n)
    phases=torch.arange(n)//(per_group*2)
    features=torch.stack((torch.log1p(phases.float()*5+1)/5,ids.float()),1)
    mask=torch.ones(n,5,dtype=torch.bool)
    # Excluded forced actions occur in every stratum.
    mask[::7,1:]=False
    logits=torch.zeros(n,5)
    frozen=(torch.arange(n)//per_group)%2==1
    logits[:,0]=1;logits[frozen,3]=2
    return features,ids[:,None],ids[:,None],mask,logits,ids.float()


def test_decision_sampling_restores_phase_source_and_freeze_quotas():
    torch.manual_seed(8)
    replay=DecisionReplay(6000)
    replay.add(decisions(),True);replay.add(decisions(10000),False)
    data=replay.sample(256)
    phases=((torch.expm1(data[0][:,0]*5).round().long()-1)//5)
    assert (data[3].sum(-1)>1).all()
    assert [int((phases==p).sum()) for p in range(3)]==list(phase_counts(256))
    for p in range(3):
        for teacher in (True,False):
            chosen=(phases==p)&((data[1][:,0]<10000)==teacher)
            assert int((data[4][chosen].argmax(-1)==3).sum())<=int(chosen.sum())//5
    assert len(replay.last_sample_ids.unique())==256
    assert torch.equal(data[1].squeeze(),data[5].long())


def test_recent_corrections_overlap_history_but_batch_never_duplicates():
    torch.manual_seed(16)
    replay=DecisionReplay(1200,recent_fraction=.5)
    for chunk in range(10):
        replay.add(decisions(chunk*1000),True)
        replay.add(decisions(100000+chunk*1000),False)
    data=replay.sample(256)
    assert len(replay.last_sample_ids.unique())==256
    assert replay.last_sample['recent_correction_rows'] in (50,51,52)
    assert torch.equal(data[1].squeeze(),data[5].long())
    recent_ids=torch.cat([b.data[-1] for b in replay.recent.buckets])
    assert int(torch.isin(replay.last_sample_ids,recent_ids).sum())>=replay.last_sample['recent_correction_rows']


def test_recent_sampling_is_valid_while_recent_and_history_are_identical():
    replay=DecisionReplay(6000,recent_fraction=.5)
    replay.add(decisions(),True);replay.add(decisions(10000),False)
    replay.sample(256)
    assert len(replay.last_sample_ids.unique())==256


def test_fifo_discards_old_decisions_in_every_phase():
    replay=DecisionReplay(1200,mode='fifo')
    for chunk in range(10):
        replay.add(decisions(chunk*1000),True)
        replay.add(decisions(100000+chunk*1000),False)
    data=replay.sample(256)
    teacher=data[1][:,0]<100000
    assert data[1][teacher].min()>=6000
    assert data[1][~teacher].min()>=106000
    assert len(replay.last_sample_ids.unique())==256
