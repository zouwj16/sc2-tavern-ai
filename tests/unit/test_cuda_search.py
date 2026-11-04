"""Opt-in CUDA checks; no model checkpoint or external training required."""
import ctypes as C


def test_reward_backup_and_terminal_values(tmp_path):
    import torch
    if not torch.cuda.is_available():
        import pytest
        pytest.skip('CUDA required')
    from sc2shop.gpu.runtime import DeviceStorage
    from sc2shop.gpu.search import Search
    env=DeviceStorage(1,tmp_path/'env')
    def predict(obs):
        return torch.zeros((1,65),device='cuda'),torch.zeros(1,device='cuda')
    search=Search(env,predict,tmp_path/'tree',simulations=2,depth=2,chance=2)
    x=search.arrays
    for v in x.values():v.zero_()
    # One traversal: root --reward2--> child --reward5--> value3 leaf.
    x['value'][0,2]=3;x['reward'][0,1]=2;x['reward'][0,2]=5
    x['children'][0,0,4,0]=1;x['outcomes'][0,0,4]=1
    x['children'][0,1,6,0]=2;x['outcomes'][0,1,6]=1
    x['path'][0]=torch.tensor([1,2],device='cuda');x['path_action'][0]=torch.tensor([4,6],device='cuda');x['length'][0]=2;x['leaf'][0]=2
    search.library.search_backup(C.byref(search.args),search.worlds.data_ptr(),search.work.state.data_ptr(),1,env.stream())
    assert x['total'][0,0,4].item()==10
    assert x['total'][0,1,6].item()==8
    assert x['visits'][0,0,4].item()==1
    assert x['visits'][0,1,6].item()==1
    # Terminal leaves must ignore any network value.
    x['fresh'].fill_(1)
    probability=torch.full((1,65),1/65,device='cuda');value=torch.tensor([123.],device='cuda')
    reward=torch.tensor([2.],device='cuda');done=torch.tensor([True],device='cuda')
    search.library.search_init(C.byref(search.args),probability.data_ptr(),value.data_ptr(),reward.data_ptr(),done.data_ptr(),2,env.stream())
    assert x['value'][0,2].item()==0
    assert x['reward'][0,2].item()==2


def test_compacted_random_streams_preserve_root_identity(tmp_path):
    import torch
    if not torch.cuda.is_available():
        import pytest
        pytest.skip('CUDA required')
    from sc2shop.gpu.runtime import DeviceStorage
    from sc2shop.gpu.search import search_library
    env=DeviceStorage(24,tmp_path/'env')
    library=search_library(env,tmp_path/'search')
    library.search_reseed.argtypes=[C.c_void_p,C.c_int,C.c_int,C.c_void_p,C.c_ulonglong,C.c_void_p]
    library.search_rng_offset.restype=C.c_size_t
    library.search_rng_bytes.restype=C.c_size_t
    offset,size=library.search_rng_offset(),library.search_rng_bytes()
    env.state.zero_()
    keys=torch.arange(8,device='cuda',dtype=torch.int64)
    library.search_reseed(env.state.data_ptr(),24,3,keys.data_ptr(),123456,env.stream())
    small=torch.zeros_like(env.state[:6]);selected=torch.tensor([3,7],device='cuda',dtype=torch.int64)
    library.search_reseed(small.data_ptr(),6,3,selected.data_ptr(),123456,env.stream())
    assert torch.equal(small[:3,offset:offset+size],env.state[9:12,offset:offset+size])
    assert torch.equal(small[3:,offset:offset+size],env.state[21:24,offset:offset+size])


def test_duplicate_chance_outcomes_share_value_once(tmp_path):
    import torch
    if not torch.cuda.is_available():
        import pytest
        pytest.skip('CUDA required')
    from sc2shop.gpu.runtime import DeviceStorage
    from sc2shop.gpu.search import Search
    env=DeviceStorage(1,tmp_path/'env')
    search=Search(env,lambda obs:None,tmp_path/'search',simulations=2,chance=2)
    x=search.arrays
    for a in x.values():a.zero_()
    search.worlds.zero_();search.work.state.zero_()
    search.library.search_rng_offset.restype=C.c_size_t
    search.library.search_rng_bytes.restype=C.c_size_t
    offset,size=search.library.search_rng_offset(),search.library.search_rng_bytes()
    search.work.state[:,offset:offset+size]=123
    x['children'][0,0,4,:]=torch.tensor([1,2],device='cuda')
    x['outcomes'][0,0,4]=2;x['action'][0]=4;x['fresh'][0]=1
    x['path'][0,0]=2;x['path_action'][0,0]=4;x['length'][0]=1;x['value'][0,1]=8;x['reward'][0,1]=2
    search.work.rewards.fill_(2)
    search.library.search_merge(C.byref(search.args),search.worlds.data_ptr(),search.work.state.data_ptr(),search.work.rewards.data_ptr(),env.stream())
    assert x['fresh'][0].item()==0 and x['leaf'][0].item()==1
    assert x['children'][0,0,4].tolist()==[1,1]
    assert x['outcomes'][0,0,4].item()==2
    search.library.search_backup(C.byref(search.args),search.worlds.data_ptr(),search.work.state.data_ptr(),1,env.stream())
    assert x['total'][0,0,4].item()==10 and x['visits'][0,0,4].item()==1
    # A difference outside RNG must remain a separate chance outcome.
    x['children'][0,0,4,1]=2;x['fresh'][0]=1;x['leaf'][0]=0;x['path'][0,0]=2
    search.work.state[0,0]=1
    search.library.search_merge(C.byref(search.args),search.worlds.data_ptr(),search.work.state.data_ptr(),search.work.rewards.data_ptr(),env.stream())
    assert x['fresh'][0].item()==1 and x['children'][0,0,4,1].item()==2
    # Equal states with different immediate rewards are different outcomes.
    search.work.state[0,0]=0;search.work.rewards.fill_(3)
    search.library.search_merge(C.byref(search.args),search.worlds.data_ptr(),search.work.state.data_ptr(),search.work.rewards.data_ptr(),env.stream())
    assert x['fresh'][0].item()==1 and x['children'][0,0,4,1].item()==2
