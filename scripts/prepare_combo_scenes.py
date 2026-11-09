"""Collect round 6-8 mixed-policy scenes and verify prepared CPU-backed resets. No optimizer."""
import argparse,ctypes as C,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','checkpoint','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--count',type=int,default=10000);p.add_argument('--batch',type=int,default=1008)
    p.add_argument('--seed',type=int,default=20261109118)
    p.add_argument('--profile',default='configs/training/ppo_protoss_scenario_pilot.json')
    a=p.parse_args()
    from sc2shop.launching.resources import inspect_host,choose,reserve
    plan=choose(inspect_host(lock_root=a.root),'train')
    with reserve(a.root,plan):
        os.environ['CUDA_VISIBLE_DEVICES']=plan['gpus'][0]['uuid'];os.sched_setaffinity(0,set(plan['learner_cpus']))
        run(a)

def run(a):
    import numpy as np,torch,jax
    from sc2shop.launching.gpu import training_profile
    from sc2shop.gpu.runtime import DeviceStorage,StaticTables,TrainingRules
    from sc2shop.gpu.evaluation import device_options
    from sc2shop.gpu.distillation import student,DistillationLearner
    from sc2shop.gpu.hero_scope import balanced_heroes,prepare_hero_slots
    from sc2shop.gpu.scenarios import schema,file_sha,ScenarioReset
    from sc2shop.gpu.diagnostics import Inspector
    from sc2shop.native.rules import default_packs,load_rules
    torch.set_num_threads(2);torch.manual_seed(a.seed)
    a.output.mkdir(parents=True,exist_ok=False)
    def write(name,data):(a.output/name).write_text(json.dumps(data,indent=2),encoding='utf8')
    profile=training_profile(json.loads((ROOT/a.profile).read_text(encoding='utf8')))
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False);ck,expansion=prepare_hero_slots(ck)
    profile['gpu_observation_encoding']=ck['architecture']['observation_encoding']
    d=DeviceStorage(a.batch,a.output/'kernels',pool_copies=profile['live_rules_effective']['pool_copies'],**device_options(profile))
    learner=DistillationLearner(student(d,ck['architecture']));learner.restore({'params':ck['model']})
    info_kernel=d.library.combo_info;info_kernel.argtypes=[C.c_void_p,C.c_void_p,C.c_int,C.c_void_p]
    prepare=d.library.combo_prepare;prepare.argtypes=[C.c_void_p,C.POINTER(StaticTables),C.POINTER(TrainingRules),C.c_int,C.c_void_p,C.c_int,C.c_void_p]
    rows=torch.empty((d.batch,10),dtype=torch.int32,device='cuda');result=torch.empty(d.batch,dtype=torch.int32,device='cuda')
    def info():info_kernel(d.state.data_ptr(),rows.data_ptr(),d.batch,d.stream());return rows
    def predict():
        obs=d.observe();logits=torch.utils.dlpack.from_dlpack(learner.predict(learner.params,*(jax.dlpack.from_dlpack(x) for x in obs))[0])
        return torch.multinomial(logits.softmax(-1),1).squeeze(1)
    def reset(offset):
        seeds=np.arange(d.batch,dtype=np.int64)+a.seed+offset
        d.reset(torch.as_tensor(seeds,device='cuda'),torch.tensor(balanced_heroes(profile,d.batch),device='cuda',dtype=torch.int32),torch.tensor([sum(1<<p for p in default_packs(int(s))) for s in seeds],device='cuda',dtype=torch.int32))
    source=dict(checkpoint=str(a.checkpoint),sha256=file_sha(a.checkpoint),update=ck['update'],profile=profile,seed=a.seed,hero_expansion=expansion)
    write('identity.json',source)
    groups={114:[],118:[]};ids={114:[],118:[]};raw=[];raw_ids=[];progress=[]
    for offset in range(0,a.count,d.batch):
        reset(offset);targets=torch.tensor(np.random.default_rng(a.seed+offset).integers(6,9,d.batch),device='cuda')
        captured=torch.zeros(d.batch,dtype=torch.bool,device='cuda');snapshots=d.state.clone()
        for tick in range(2000):
            x=info();take=(x[:,0]==targets)&(x[:,2]==1)&(x[:,4]>=1)&~captured
            snapshots[take]=d.state[take];captured|=take
            if tick%16==15 and bool(((x[:,0]>targets)|captured).all()):break
            d.advance(predict(),d.rewards,d.dones,autoreset=False)
        else:raise RuntimeError('Collection exceeded action bound')
        captured[min(d.batch,a.count-offset):]=False
        kept=captured.cpu();raw.append(snapshots[captured].cpu());raw_ids.extend((torch.nonzero(kept).flatten()+offset).tolist())
        for target in (114,118):
            d.state.copy_(snapshots)
            prepare(d.state.data_ptr(),C.byref(d.arguments),C.byref(d.rules),target,result.data_ptr(),d.batch,d.stream())
            ok=(result==1)&captured
            groups[target].append(d.state[ok].cpu());ids[target].extend((torch.nonzero(ok.cpu()).flatten()+offset).tolist())
        progress.append(dict(generated=min(offset+d.batch,a.count),captured=sum(len(x) for x in raw),eligible={k:len(v) for k,v in ids.items()}))
        write('progress.json',progress);print(json.dumps(progress[-1]),flush=True)
    raw=torch.cat(raw);raw_ids=torch.tensor(raw_ids)
    torch.save(dict(worlds=raw,source_ids=raw_ids,source=source,schema=schema(d)),a.output/'source-scenes.pt')
    split_counts={}
    for split in ('train','validation'):
        data=[];source_ids=[];labels=[]
        candidates={}
        for target in (114,118):
            g=torch.cat(groups[target]);identities=torch.tensor(ids[target]);mask=(identities%5==0) if split=='validation' else (identities%5!=0)
            candidates[target]=(g[mask],identities[mask])
        count=min(len(x[0]) for x in candidates.values())
        if count<32:raise ValueError('Not enough pack-compatible scenes for '+split)
        for target,(g,identities) in candidates.items():
            chosen=torch.randperm(len(g))[:count];data.append(g[chosen]);source_ids.append(identities[chosen]);labels.extend([target]*count)
        bank=dict(worlds=torch.cat(data),source_ids=torch.cat(source_ids),targets=torch.tensor(labels),source=source,schema=schema(d),reset_mode='prepared',split=split,construction='one extra target in empty reserve, rounds6-8, original pack mask retained')
        torch.save(bank,a.output/(split+'.pt'));split_counts[split]={str(k):count for k in candidates}
    # Validate every injection against the unchanged source scene, including pack, economy and board.
    layout=Inspector(d,a.output/'kernels').layout;W=layout['World'];D=layout['Card'];rules=load_rules()
    raw_by_id={int(v):row for v,row in zip(raw_ids,raw)}
    hist={};sets={}
    for split in ('train','validation'):
        bank=torch.load(a.output/(split+'.pt'),weights_only=False);sets[split]=set(bank['source_ids'].tolist())
        words=bank['worlds'].view(torch.int32);hist[split]={}
        for row,ident,target in zip(bank['worlds'],bank['source_ids'],bank['targets']):
            old=raw_by_id[int(ident)];v=row.view(torch.int32);o=old.view(torch.int32);target=int(target)
            assert 6<=int(v[W['round']//4])<=8
            assert int(v[W['pack_mask']//4])&(1<<rules.templates[target].pack)
            assert v[W['pack_mask']//4]==o[W['pack_mask']//4]
            for start,end in [(W['board'],W['board']+8*D['size']),(W['player'],W['positions']),(W['remaining'],W['remaining']+len(d.metadata.arrays['templates'])*4)]:assert torch.equal(row[start:end],old[start:end])
            shop=v[W['shop']//4:W['shop']//4+15];before=o[W['shop']//4:W['shop']//4+15];changed=torch.nonzero(shop!=before).flatten()
            assert len(changed)==1 and 9<=int(changed[0])<=14 and int(before[changed[0]])==0 and int(shop[changed[0]])==target
        hist[split]['rounds']={str(int(r)):int((words[:,W['round']//4]==r).sum()) for r in (6,7,8)}
        hist[split]['full_boards']=int(sum(all(int(row.view(torch.int32)[(W['board']+s*D['size']+D['present'])//4]) for s in range(1,8)) for row in bank['worlds']))
    assert not sets['train']&sets['validation']
    # Missing packs, wrong rounds and full reserves must be rejected without state mutation.
    fixture=torch.load(a.output/'train.pt',weights_only=False)['worlds']
    for target in (114,118):
        for invalid in ('pack','round','reserve'):
            d.state.copy_(fixture[torch.arange(d.batch)%len(fixture)])
            words=d.state.view(torch.int32)
            if invalid=='pack':words[:,W['pack_mask']//4]&=~(1<<rules.templates[target].pack)
            elif invalid=='round':words[:,W['round']//4]=5
            else:words[:,W['shop']//4+9:W['shop']//4+15]=target
            before=d.state.clone()
            prepare(d.state.data_ptr(),C.byref(d.arguments),C.byref(d.rules),target,result.data_ptr(),d.batch,d.stream())
            assert not bool(result.any()) and torch.equal(before,d.state)
    bank=a.output/'train.pt';curriculum=ScenarioReset(d,bank,file_sha(bank),.15,1024)
    reset(0);selected=torch.empty(d.batch,dtype=torch.int32,device='cuda');curriculum.apply(probability=1.,selected=selected)
    expected=curriculum.bank[selected.long()];actual=d.state
    for start,end in [(W['shop'],W['shop']+15*4),(W['board'],W['board']+8*D['size']),(W['pack_mask'],W['pack_mask']+4)]:assert torch.equal(actual[:,start:end],expected[:,start:end])
    before=d.state.clone();curriculum.apply(torch.zeros(d.batch,dtype=torch.bool,device='cuda'));assert torch.equal(before,d.state)
    d.set_banned_card_sales([114,118]);obs=d.observe();words=d.state.view(torch.int32)
    for s in range(9,15):
        id=words[:,W['shop']//4+s];assert not bool(obs[3][:,38+s][(id==114)|(id==118)].any())
    for s in range(1,8):
        id=words[:,(W['board']+s*D['size']+D['template_id'])//4];assert not bool(obs[3][:,19+s][(id==114)|(id==118)].any())
    for _ in range(64):d.advance(predict(),d.rewards,d.dones,autoreset=False)
    torch.cuda.synchronize();assert torch.isfinite(d.rewards).all()
    assert int(curriculum.stats[2:].sum())==0
    report=dict(passed=True,generated=a.count,captured=len(raw),splits=split_counts,histograms=hist,source_disjoint=True,pack_and_inventory_checks=True,no_kerrigan_injection=True,sale_ban_masks=True,finite_rollout=True,reset_mode='prepared',world_bytes=d.state_bytes,train_sha256=file_sha(bank),validation_sha256=file_sha(a.output/'validation.pt'))
    write('summary.json',report);print(json.dumps(report),flush=True)

if __name__=='__main__':main()
