import numpy as np
import pytest
import torch

from sc2shop.gpu.distillation_history import FullHistoryReplay, HistoryBucket
from tests.unit.test_distillation_sampling import decisions


def test_history_keeps_all_admitted_rows_and_samples_across_old_chunks(tmp_path):
    replay=FullHistoryReplay(tmp_path/'history',10**9,cache_bytes=50000)
    admitted=0
    for chunk in range(20):
        for teacher,start in ((True,chunk*1000),(False,100000+chunk*1000)):
            data=decisions(start)
            admitted+=int((data[3].sum(-1)>1).sum())
            replay.add(data,teacher)
    assert len(replay.teacher)+len(replay.correction)==admitted
    data=replay.sample(256)
    assert len(replay.last_sample_ids.unique())==256
    assert torch.equal(data[1].squeeze(),data[5].long())
    teachers=data[1][:,0]<100000
    assert (data[1][teachers]<5000).any() and (data[1][teachers]>=15000).any()
    assert replay.last_sample['phase_rows']==[86,85,85]
    assert replay.last_sample['source_phase_rows']==[51,35,51,34,51,34]
    assert replay.last_sample['evicted_rows']==0
    assert replay.cache.bytes<=50000


def test_restore_exact_prefix_and_sampling_rng_after_source_keeps_growing(tmp_path):
    replay=FullHistoryReplay(tmp_path/'source',10**9)
    replay.add(decisions(),True);replay.add(decisions(10000),False)
    saved=replay.snapshot()
    expected=replay.sample(256)
    replay.add(decisions(20000),True)
    restored=FullHistoryReplay(tmp_path/'restored',10**9)
    restored.restore(saved,torch.device('cpu'))
    actual=restored.sample(256)
    assert all(torch.equal(a,b) for a,b in zip(expected,actual))
    assert restored.rows_seen==saved['rows_seen']
    restored.add(decisions(30000),False)
    assert len(restored.correction)>len(replay.correction)


def test_raw_float_bits_are_preserved_and_corrupt_prefix_rejected(tmp_path):
    bits=np.array([0,0x80000000,0x7fc00001,0x7fc00002],dtype=np.uint32)
    bucket=HistoryBucket(tmp_path/'raw.bin')
    bucket.add((np.arange(4),bits.view(np.float32)))
    ids,values=bucket.take(4,np.random.default_rng(1))
    np.testing.assert_array_equal(values.view(np.uint32),bits[ids])
    saved=bucket.snapshot()
    with bucket.path.open('r+b') as stream:stream.write(b'corrupt!')
    with pytest.raises(ValueError,match='checksum'):
        HistoryBucket(tmp_path/'restore.bin').restore(saved)


def test_safety_budget_fails_without_evicting_or_admitting_partial_batch(tmp_path):
    replay=FullHistoryReplay(tmp_path/'history',1)
    with pytest.raises(ValueError,match='refusing to discard'):
        replay.add(decisions(),True)
    assert len(replay.teacher)==0 and replay.rows_seen==0
