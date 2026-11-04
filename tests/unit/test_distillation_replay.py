import torch
from sc2shop.gpu.distillation_replay import DeviceReplay,Reservoir,Recent


def test_reservoir_samples_span_history_without_duplicates():
    torch.manual_seed(13)
    reservoir=Reservoir(1000)
    for chunk in range(10):
        ids=torch.arange(chunk*1000,(chunk+1)*1000)
        reservoir.add((ids,ids*3))
    ids,labels=reservoir.take(1000)
    assert len(torch.unique(ids))==1000
    assert torch.equal(labels,ids*3)
    assert set((ids//1000).tolist())==set(range(10))
    assert reservoir.seen==10000


def test_supervision_mix_has_exact_fraction_and_distinct_rows():
    replay=DeviceReplay(2000)
    replay.add((torch.arange(2000),),True)
    replay.add((torch.arange(2000,4000),),False)
    ids,=replay.sample(1000)
    assert (ids<2000).sum()==600
    assert len(torch.unique(ids))==1000


def test_fifo_keeps_newest_rows_in_natural_composition():
    torch.manual_seed(13)
    replay=DeviceReplay(1000,mode='fifo')
    for chunk in range(5):
        replay.add((torch.arange(chunk*600,(chunk+1)*600),),chunk%2==0)
    ids,=replay.teacher.take(1000)
    assert sorted(ids.tolist())==list(range(1400,1800))+list(range(2400,3000))
    assert replay.teacher.seen==1800 and replay.teacher.last_added==600
    ids,=replay.sample(1000)
    assert (ids//600%2==0).sum()==600 and len(torch.unique(ids))==1000


def test_fifo_ring_wraps_and_preserves_row_alignment_without_reallocating():
    fifo=Recent(13);expected=[];pointers=None
    for start,count in [(0,4),(4,7),(11,0),(11,5),(16,3),(19,9),(28,2)]:
        ids=torch.arange(start,start+count)
        fifo.add((ids,torch.stack((ids*3,ids*7),-1)))
        expected=(expected+ids.tolist())[-13:]
        assert len(fifo)==len(expected)
        if pointers is None:pointers=tuple(x.data_ptr() for x in fifo.storage)
        assert tuple(x.data_ptr() for x in fifo.storage)==pointers
        rows,labels=fifo.take(len(fifo))
        assert sorted(rows.tolist())==sorted(expected)
        assert torch.equal(labels,torch.stack((rows*3,rows*7),-1))
    assert fifo.seen==30 and fifo.last_added==2


def test_fifo_oversized_append_replaces_membership_and_does_not_alias_input():
    fifo=Recent(5);fifo.add((torch.arange(3),))
    pointer=fifo.storage[0].data_ptr()
    source=torch.arange(10,27);fifo.add((source,));source.fill_(-1)
    assert fifo.storage[0].data_ptr()==pointer
    assert sorted(fifo.take(5)[0].tolist())==list(range(22,27))
    assert fifo.seen==20 and fifo.last_added==5
    fifo.add((torch.arange(27,30),))
    assert sorted(fifo.take(5)[0].tolist())==list(range(25,30))
