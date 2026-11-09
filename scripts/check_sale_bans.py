"""Offline CUDA regression: live sale masks preserve worlds and ordinary observations."""
import argparse,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--bank',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    from sc2shop.launching.resources import inspect_host,choose,reserve
    plan=choose(inspect_host(lock_root=a.root),'train')
    with reserve(a.root,plan):
        os.environ['CUDA_VISIBLE_DEVICES']=plan['gpus'][0]['uuid'];os.sched_setaffinity(0,set(plan['learner_cpus']))
        check(a)

def check(a):
    import torch
    from sc2shop.gpu.runtime import DeviceStorage
    from sc2shop.gpu.diagnostics import Inspector
    a.output.mkdir(parents=True,exist_ok=True)
    d=DeviceStorage(4,a.output/'kernels')
    layout=Inspector(d,a.output/'kernels').layout;W=layout['World'];D=layout['Card']
    bank=torch.load(a.bank,map_location='cpu',weights_only=False,mmap=True)
    d.state.copy_(bank['worlds'][:4])
    words=d.state.view(torch.int32)
    for slot in range(9,15):words[:,W['shop']//4+slot]=76 if slot%2 else 42
    for slot in range(1,8):
        base=(W['board']+slot*D['size'])//4
        words[:,base+D['present']//4]=1;words[:,base+D['flags']//4]=0
        words[:,base+D['template_id']//4]=76 if slot%2 else -1
    words[:,W['turn_steps']//4]=0
    before=d.state.clone();obs=[x.clone() for x in d.observe()]
    assert obs[3][:,47].all() and obs[3][:,20].any()
    cpu_rng=torch.get_rng_state();gpu_rng=torch.cuda.get_rng_state()
    d.set_banned_card_sales([76]);masked=[x.clone() for x in d.observe()]
    expected=obs[3].clone()
    expected[:,[20,22,24,26,47,49,51]]=False
    assert torch.equal(masked[3],expected)
    assert all(torch.equal(x,y) for x,y in zip(obs[:3],masked[:3]))
    assert torch.equal(d.state,before)
    assert torch.equal(cpu_rng,torch.get_rng_state()) and torch.equal(gpu_rng,torch.cuda.get_rng_state())
    d.set_banned_card_sales([42]);other=d.observe()[3].clone()
    expected=obs[3].clone();expected[:,[48,50,52]]=False
    assert torch.equal(other,expected)
    d.set_banned_card_sales([])
    assert all(torch.equal(x,y) for x,y in zip(obs,d.observe()))
    assert torch.equal(d.state,before)
    # Generated negative template IDs are deliberately present above: never index the bitmap with them.
    result=dict(passed=True,world_bytes=d.state_bytes,add_replace_clear=True,
        reserve_and_board=True,other_actions_unchanged=True,worlds_rng_observations_preserved=True)
    (a.output/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))

if __name__=='__main__':main()
