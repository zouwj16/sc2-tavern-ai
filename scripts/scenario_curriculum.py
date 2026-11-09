"""Collect private reset banks, benchmark resets, and measure conditional queen formation."""
import argparse,json,os,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['collect','probe','benchmark','replay'])
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--bank',type=Path)
    p.add_argument('--evidence',type=Path)
    p.add_argument('--injection-count',type=int,choices=[1,2],help='conditional probe only; default tests both')
    p.add_argument('--ban-sales',type=int,nargs='+',help='Explicit constrained probe only; default evaluation permits sales')
    p.add_argument('--count',type=int,default=10000)
    p.add_argument('--batch',type=int,default=1024)
    p.add_argument('--seed',type=int,default=202611090)
    p.add_argument('--gpu',type=int)
    p.add_argument('--profile',default='configs/training/ppo.json')
    a=p.parse_args()
    if a.ban_sales and a.action!='probe':p.error('--ban-sales is only supported for labelled probes')
    from sc2shop.launching.resources import inspect_host,choose,reserve
    plan=choose(inspect_host(lock_root=a.root),'train',None if a.gpu is None else [a.gpu])
    with reserve(a.root,plan):
        os.environ['CUDA_VISIBLE_DEVICES']=plan['gpus'][0]['uuid']
        os.sched_setaffinity(0,set(plan['learner_cpus']))
        run(a)


def run(a):
    import torch,numpy as np,jax
    from sc2shop.launching.gpu import training_profile
    from sc2shop.gpu.runtime import DeviceStorage
    from sc2shop.gpu.evaluation import device_options
    from sc2shop.gpu.distillation import student,DistillationLearner
    from sc2shop.gpu.hero_scope import balanced_heroes,prepare_hero_slots
    from sc2shop.gpu.scenarios import info,schema,file_sha,ScenarioReset
    from sc2shop.native.rules import default_packs
    from sc2shop.rl.monitoring import atomic_json
    torch.set_num_threads(2);torch.manual_seed(a.seed)
    a.output.mkdir(parents=True,exist_ok=True)
    profile=training_profile(json.loads((ROOT/a.profile).read_text('utf8')))
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    ck,_=prepare_hero_slots(ck)
    profile['gpu_observation_encoding']=ck['architecture']['observation_encoding']
    if 'policy_descriptors' in ck['architecture']:profile['policy_descriptors']=ck['architecture']['policy_descriptors']
    d=DeviceStorage(a.batch,a.output/'kernels',pool_copies=profile['live_rules_effective']['pool_copies'],**device_options(profile))
    if a.ban_sales:d.set_banned_card_sales(a.ban_sales)
    learner=DistillationLearner(student(d,ck['architecture']))
    learner.restore({'params':ck.get('jax_learner',{}).get('params',ck['model'])})
    rows=torch.empty((d.batch,8),dtype=torch.int32,device='cuda')
    def predict(stochastic):
        obs=d.observe()
        logits=torch.utils.dlpack.from_dlpack(learner.predict(learner.params,*(jax.dlpack.from_dlpack(t) for t in obs))[0])
        return torch.multinomial(logits.softmax(-1),1).squeeze(-1) if stochastic else logits.argmax(-1)
    def reset(offset):
        seeds=np.arange(d.batch,dtype=np.int64)+a.seed+offset
        d.reset(torch.as_tensor(seeds,device='cuda'),torch.tensor(balanced_heroes(profile,d.batch),dtype=torch.int32,device='cuda'),
                torch.tensor([sum(1<<p for p in default_packs(int(s))) for s in seeds],dtype=torch.int32,device='cuda'))
    identity=dict(checkpoint=str(a.checkpoint),checkpoint_sha256=file_sha(a.checkpoint),seed=a.seed,
                  schema=schema(d),world_bytes=d.state_bytes,profile=profile,banned_card_sales=list(d.banned_card_sales))
    atomic_json(a.output/'identity.json',identity)
    if a.action=='collect':
        batches=[];source_ids=[];summary=[]
        for offset in range(0,a.count,d.batch):
            reset(offset);target=torch.as_tensor(np.random.default_rng(a.seed+offset).integers(9,16,d.batch),device='cuda')
            captured=torch.zeros(d.batch,dtype=torch.bool,device='cuda');snapshots=torch.zeros_like(d.state)
            queens=torch.zeros(d.batch,dtype=torch.bool,device='cuda');selected_tier=torch.zeros(d.batch,dtype=torch.int32,device='cuda')
            for tick in range(4000):
                x=info(d,rows);queens|=x[:,3]>0
                take=(x[:,0]==target)&(x[:,2]==1)&~captured
                snapshots[take]=d.state[take];selected_tier[take]=x[take,1];captured|=take
                d.advance(predict(True),d.rewards,d.dones,autoreset=False)
                if tick%16==15 and bool(d.dones.all()):break
            else:raise RuntimeError('Collection exceeded the episode bound')
            valid=min(d.batch,a.count-offset)
            keep=(captured&(selected_tier==6)).cpu();keep[valid:]=False
            ids=np.flatnonzero(keep.numpy())+offset
            batches.append(snapshots[keep.to('cuda')].cpu());source_ids.extend(ids.tolist())
            row=dict(generated=min(offset+d.batch,a.count),eligible=sum(len(b) for b in batches),
                     natural_queen=int(queens[:valid].sum()),games=valid,ticks=tick+1)
            summary.append(row);atomic_json(a.output/'progress.json',dict(batches=summary));print(json.dumps(row),flush=True)
        worlds=torch.cat(batches);ids=torch.tensor(source_ids)
        # Split by source episode before any injections or repeated resets.
        validation=(ids%5==0)
        for name,mask in [('train',~validation),('validation',validation)]:
            if not int(mask.sum()):raise ValueError('No scenes in '+name)
            torch.save(dict(worlds=worlds[mask].contiguous(),schema=schema(d),source_ids=ids[mask],
                source=identity,selection='one safe decision in a random round 9..15, then tier==6',split=name),a.output/(name+'.pt'))
        atomic_json(a.output/'summary.json',dict(generated=a.count,eligible=len(worlds),train=int((~validation).sum()),
            validation=int(validation.sum()),natural_queens=sum(x['natural_queen'] for x in summary),
            train_sha256=file_sha(a.output/'train.pt'),validation_sha256=file_sha(a.output/'validation.pt')))
    elif a.action=='probe':
        from sc2shop.gpu.diagnostics import Inspector
        inspector=Inspector(d,a.output/'kernels');W=inspector.layout['World'];D=inspector.layout['Card']
        def classify(snapshot):
            formed=sacrificed=False
            for slot in range(1,8):
                base=W['board']+slot*D['size']
                scalar=lambda key:int(np.frombuffer(snapshot[base+D[key]:base+D[key]+4],dtype=np.int32)[0])
                if not scalar('present') or scalar('template_id')!=76 or scalar('subtype')!=1 or scalar('behavior')!=4:continue
                units=np.frombuffer(snapshot[base+D['units']:base+D['units']+2*scalar('unit_count')],dtype=np.uint16)
                if d.metadata.units['KerriganChar'] not in units:continue
                formed=True
                offset=W['positions']+4*(d.metadata.positions['gv_献祭生命值']+slot)
                sacrificed|=float(np.frombuffer(snapshot[offset:offset+4],dtype=np.float32)[0])>0
            return formed,sacrificed
        results={}
        curriculum=ScenarioReset(d,a.bank,file_sha(a.bank),cache_size=a.batch) if a.bank else None
        for mode in ([a.injection_count] if curriculum and a.injection_count else [1,2] if curriculum else [0]):
            for stochastic in (False,True):
                torch.manual_seed(a.seed)
                total=success=sacrificed=0;evidence=[];reserve_audit=[]
                for offset in range(0,a.count,d.batch):
                    reset(offset)
                    if curriculum:
                        # Independent source split; same sampled sources and injection RNG for both policies.
                        indices=(torch.arange(d.batch)+offset)%len(curriculum.host_bank)
                        curriculum.refresh(indices[:len(curriculum.bank)])
                        curriculum.apply(probability=1.,inject=mode)
                    seen=torch.zeros(d.batch,dtype=torch.bool,device='cuda')
                    first_queen=torch.zeros_like(d.state)
                    initial_worlds=d.state.clone()
                    if mode:
                        words=d.state.view(torch.int32)
                        injected_ids=words[:,W['next_shop_id']//4,None].clone()-torch.arange(mode,device='cuda')[None,:]
                        sold=torch.zeros((d.batch,mode),dtype=torch.bool,device='cuda')
                        played=torch.zeros_like(sold);early_sold=torch.zeros_like(sold)
                        board_sales=torch.zeros(d.batch,dtype=torch.int32,device='cuda')
                    actions_history=torch.empty((4000,d.batch),dtype=torch.int64,device='cuda')
                    for tick in range(4000):
                        action=predict(stochastic);actions_history[tick]=action
                        if mode:
                            alive=words[:,W['done']//4]==0
                            shop_ids=words[:,W['shop_ids']//4:W['shop_ids']//4+15]
                            sell_id=shop_ids.gather(1,(action-38).clamp(0,14)[:,None])
                            play_id=shop_ids.gather(1,(action-32).clamp(0,14)[:,None])
                            selling=(alive&(action>=47)&(action<53))[:,None]&(sell_id==injected_ids)
                            sold|=selling
                            if tick<10:early_sold|=selling
                            played|=(alive&(action>=41)&(action<47))[:,None]&(play_id==injected_ids)
                            board_column=W['board']//4+(action-19).clamp(0,7)*(D['size']//4)+D['template_id']//4
                            board_sales+=(alive&(action>=20)&(action<27)&(words.gather(1,board_column[:,None]).squeeze(1)==76)).int()
                        d.advance(action,d.rewards,d.dones,autoreset=False)
                        queen=info(d,rows)[:,3]>0;first=queen&~seen
                        first_queen[first]=d.state[first];seen|=queen
                        if tick%16==15 and bool(d.dones.all()):break
                    else:raise RuntimeError('Probe exceeded episode bound')
                    valid=min(d.batch,a.count-offset);total+=valid
                    if mode:
                        held=(words[:,W['shop_ids']//4+9:W['shop_ids']//4+15,None]==injected_ids[:,None,:]).any(1)
                        reserve_audit.append(dict(injected=valid*mode,sold_cards=int(sold[:valid].sum()),
                            any_sold_games=int(sold[:valid].any(1).sum()),all_sold_games=int(sold[:valid].all(1).sum()),
                            sold_within_10_actions=int(early_sold[:valid].sum()),
                            played_cards=int(played[:valid].sum()),any_played_games=int(played[:valid].any(1).sum()),
                            both_played_games=int(played[:valid].all(1).sum()),still_reserved_cards=int(held[:valid].sum()),
                            any_still_reserved_games=int(held[:valid].any(1).sum()),
                            other_disappeared_cards=int((~sold[:valid]&~played[:valid]&~held[:valid]).sum()),
                            kerrigan_board_sale_events=int(board_sales[:valid].sum()),
                            any_kerrigan_board_sale_games=int((board_sales[:valid]>0).sum())))
                    indices=torch.nonzero(seen[:valid]).flatten()
                    snapshots=first_queen[indices].cpu().numpy()
                    for index,snapshot in zip(indices.tolist(),snapshots):
                        formed,sac=classify(snapshot);success+=formed;sacrificed+=sac
                        if formed and len(evidence)<16:
                            evidence.append(dict(case=offset+index,initial=initial_worlds[index].cpu(),
                                first_queen=torch.from_numpy(snapshot.copy()),actions=actions_history[:tick+1,index].cpu(),sacrificed=sac))
                label=f'{mode}-'+('sample' if stochastic else 'argmax')
                results[label]=dict(success=success,total=total,rate=success/total,sacrificed_queen=sacrificed,
                    held_out_source_count=len(curriculum.host_bank) if curriculum else None,
                    criterion='live template 76, subtype 1, QUEEN behavior, real KerriganChar unit')
                if reserve_audit:
                    results[label]['reserve_audit']={k:sum(row[k] for row in reserve_audit) for k in reserve_audit[0]}
                    results[label]['reserve_audit']['scope']='Injected reserve copies tracked by unique shop ID; played counts attempts; board sales include any template-76 card'
                if evidence:torch.save(evidence,a.output/(label+'-evidence.pt'))
                atomic_json(a.output/'summary.json',results);print(json.dumps({label:results[label]}),flush=True)
    elif a.action=='replay':
        if a.batch!=1 or a.evidence is None:raise ValueError('Replay requires --batch 1 --evidence FILE')
        records=torch.load(a.evidence,map_location='cpu',weights_only=False)
        replayed=[]
        for record in records:
            d.state[0].copy_(record['initial'])
            for tick,action in enumerate(record['actions'].tolist()):
                if not bool(d.observe()[3][0,action]):raise ValueError(f'Illegal recorded action at {tick}')
                d.advance(torch.tensor([action],device='cuda',dtype=torch.int64),d.rewards,d.dones,autoreset=False)
                if int(info(d,rows)[0,3]):
                    if not torch.equal(d.state[0].cpu(),record['first_queen']):raise ValueError('First-queen state differs on replay')
                    replayed.append(dict(case=record['case'],actions_until_queen=tick+1,exact_state=True));break
            else:raise ValueError('Recorded trace did not form a queen')
        atomic_json(a.output/'summary.json',dict(passed=True,replayed=replayed));print(json.dumps(replayed),flush=True)
    else:
        reset(0)
        curriculum=ScenarioReset(d,a.bank,file_sha(a.bank),cache_size=1024)
        result={}
        def timed(fn,repeats=40):
            for _ in range(3):fn()
            torch.cuda.synchronize();start=time.perf_counter()
            for _ in range(repeats):fn()
            torch.cuda.synchronize();return (time.perf_counter()-start)*1000/repeats
        # Benchmark excludes policy inference, includes reset+observation and host cache gather/copy separately.
        seeds=torch.arange(d.batch,device='cuda',dtype=torch.int64)+a.seed
        heroes=torch.tensor(balanced_heroes(profile,d.batch),device='cuda',dtype=torch.int32)
        packs=torch.tensor([sum(1<<p for p in default_packs(a.seed+i)) for i in range(d.batch)],device='cuda',dtype=torch.int32)
        fn=lambda:d.reset(seeds,heroes,packs)
        result['normal_reset_ms']=timed(fn)
        before=d.state.clone();obs=tuple(x.clone() for x in d.observe())
        curriculum.apply(probability=0.)
        assert torch.equal(before,d.state),'Zero-probability reset changed state'
        assert all(torch.equal(x,y) for x,y in zip(obs,d.observe()))
        selected=torch.empty(d.batch,dtype=torch.int32,device='cuda')
        curriculum.apply(probability=1.,selected=selected)
        x=info(d,rows).cpu();assert bool((x[:,1]==6).all()) and bool(((x[:,6]>=0)&(x[:,7]==0)).all())
        bank_info=torch.empty((len(curriculum.bank),8),dtype=torch.int32,device='cuda')
        d.library.scenario_info(curriculum.bank.data_ptr(),bank_info.data_ptr(),len(curriculum.bank),d.stream())
        original=bank_info[selected.long()].cpu()
        added=x[:,4]-original[:,4]
        assert bool(((added==1)|(added==2)).all()),'Did not inject exactly one or two copies'
        assert torch.equal(original[:,6]-x[:,6],added),'Existing reserve cards were replaced'
        assert torch.equal(original[:,0],x[:,0]),'Source round was not preserved'
        assert torch.equal(original[:,5],x[:,5]),'Source board changed during reset'
        assert bool(torch.isfinite(d.observe()[0]).all())
        # Repeated restore, fresh random future, and reset-only gating are all independently checked.
        snapshot=d.state.clone();curriculum.apply(torch.zeros(d.batch,dtype=torch.bool,device='cuda'))
        assert torch.equal(snapshot,d.state),'Nonterminal world was overwritten'
        d.scenario_reset=curriculum
        result['mixed_reset_ms']=timed(fn)
        result['cache_refresh_ms']=timed(curriculum.refresh)
        def rollout():
            if d.scenario_reset:d.scenario_reset.refresh()
            for _ in range(64):
                mask=d.observe()[3]
                # Prefer ending the round, but resolve mandatory choices legally.
                action=mask.int().argmax(-1)
                d.advance(action,d.rewards,d.dones)
        d.scenario_reset=None;fn();result['normal_endturn_rollout_ms']=timed(rollout,10)
        d.scenario_reset=curriculum;fn();result['mixed_endturn_rollout_ms']=timed(rollout,10)
        assert bool(torch.isfinite(d.rewards).all())
        # Checkpoint-equivalent restore must reproduce cache selection and future worlds.
        saved_worlds=d.state.clone();saved_stats=curriculum.stats.clone();saved_indices=curriculum.indices.clone();rng=torch.get_rng_state()
        rollout();expected=d.state.clone();expected_stats=curriculum.stats.clone()
        d.state.copy_(saved_worlds);curriculum.stats.copy_(saved_stats);curriculum.refresh(saved_indices);torch.set_rng_state(rng)
        rollout();assert torch.equal(expected,d.state) and torch.equal(expected_stats,curriculum.stats),'Resume replay differs'
        def policy_rollout():
            if d.scenario_reset:d.scenario_reset.refresh()
            for _ in range(64):d.advance(predict(True),d.rewards,d.dones)
        for name,enabled in [('normal',False),('mixed',True)]:
            d.scenario_reset=curriculum if enabled else None
            curriculum.probability=.15;torch.manual_seed(a.seed);fn()
            for _ in range(8):policy_rollout()
            result[name+'_policy_rollout_ms']=timed(policy_rollout,8)
        result['policy_sampling_ratio']=result['mixed_policy_rollout_ms']/result['normal_policy_rollout_ms']
        result.update(curriculum.report(),batch=d.batch,checks_passed=True,
                      benchmark='64-step all-end-turn stress, includes host cache refill; not PPO throughput')
        atomic_json(a.output/'summary.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
