"""Paired trained-policy CUDA/JAX search quality and latency benchmark."""
import argparse
import json
import os
from pathlib import Path
import time
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--run',type=Path,help='run directory containing gpu_config.json (environment and evaluation rules)')
    p.add_argument('--checkpoint',type=Path,help='checkpoint to search with; defaults to run/final.pt')
    p.add_argument('--environment',default='configs/training/distill_environment.json',
                   help='repository-relative environment config, used when --run is omitted')
    p.add_argument('--search-module',type=Path)
    p.add_argument('--batch',type=int,default=48)
    p.add_argument('--chunks',type=int,default=1)
    p.add_argument('--budgets',default='0,8,16,32')
    p.add_argument('--depth',type=int,default=4)
    p.add_argument('--exploration',type=float,default=1.5)
    p.add_argument('--chance',type=int,default=2)
    p.add_argument('--topk',type=int,default=5)
    p.add_argument('--parallel',type=int,default=1)
    p.add_argument('--compact',action='store_true')
    p.add_argument('--start-round',type=int,default=1,help='Search from this round; earlier decisions use argmax (enables compaction)')
    p.add_argument('--merge-outcomes',action='store_true')
    p.add_argument('--trace-actions',action='store_true')
    p.add_argument('--method',choices=['mcts','one_step'],default='mcts')
    p.add_argument('--prior-weight',type=float,default=.1)
    p.add_argument('--horizon',type=int,default=1)
    p.add_argument('--transition-block',type=int,default=0,help='0 uses the frozen environment launch geometry')
    p.add_argument('--probe-only',action='store_true')
    p.add_argument('--probe-round',type=int,default=10)
    p.add_argument('--individual-probes',type=int,default=0)
    p.add_argument('--full-evaluation',action='store_true')
    p.add_argument('--scoring',choices=['permanent','training'],default='permanent')
    p.add_argument('--frozen-predictor',action='store_true')
    p.add_argument('--confidence',type=float,default=1.01)
    p.add_argument('--final',default='visits',choices=['visits','q'])
    p.add_argument('--seed',type=int,default=271041000)
    a=p.parse_args()
    if a.start_round>1:a.compact=True
    from sc2shop.launching.resources import inspect_host,choose,reserve
    if a.run is None and a.checkpoint is None: p.error('give --run and/or --checkpoint')
    plan=choose(inspect_host(lock_root=a.root),'distill')
    with reserve(a.root,plan):
        os.environ['CUDA_VISIBLE_DEVICES']=plan['gpus'][0]['uuid']
        os.sched_setaffinity(0,set(plan['learner_cpus']))
        run(a,plan)


def run(a,plan):
    import numpy as np
    import hashlib
    import torch
    import jax
    from sc2shop.gpu.runtime import DeviceStorage
    from sc2shop.gpu.evaluation import device_options
    from sc2shop.gpu.distillation import student,DistillationLearner
    from sc2shop.native.rules import default_packs
    from sc2shop.gpu.hero_scope import hero_ids
    if a.search_module:
        import importlib.util,sys
        spec=importlib.util.spec_from_file_location('sc2shop.gpu.search',a.search_module)
        mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    from sc2shop.gpu.search import Search,ParallelSearch,OneStepSearch,CompactedSearch,fork_storage
    torch.set_num_threads(2)
    folder=a.run
    checkpoint_path=a.checkpoint or folder/'final.pt'
    if folder is not None:
        config=json.loads((folder/'gpu_config.json').read_text());profile=config['environment']
    else:
        from sc2shop.distillation.environment import load_environment
        config={};profile=load_environment(Path(__file__).resolve().parents[2],a.environment)
        folder=a.output
    checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
    architecture=checkpoint.get('architecture',config.get('architecture'))
    profile.setdefault('gpu_observation_encoding',architecture.get('observation_encoding','descriptors'))
    if architecture.get('policy_descriptors') is not None:
        profile=dict(profile,policy_descriptors=architecture['policy_descriptors'])
    if a.scoring=='permanent':
        from sc2shop.rl.evaluation_scoring import evaluation_profile
        profile=evaluation_profile(profile,folder)
    heroes=np.asarray(hero_ids(profile),dtype=np.int32)
    a.output.mkdir(parents=True,exist_ok=True)
    env=DeviceStorage(a.batch,a.output/'environment',pool_copies=profile['live_rules_effective']['pool_copies'],**device_options(profile))
    learner=DistillationLearner(student(env,architecture))
    learner.restore({'params':checkpoint['model']})
    def predict(obs):
        return tuple(torch.utils.dlpack.from_dlpack(x) for x in learner.predict(learner.params,*(jax.dlpack.from_dlpack(x) for x in obs)))
    original_predict=predict
    if a.frozen_predictor:
        if a.search_module:
            spec=importlib.util.spec_from_file_location('sc2shop.gpu.frozen_inference',a.search_module.with_name('frozen_inference.py'))
            mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
        from sc2shop.gpu.frozen_inference import FrozenPredictor
        predict=FrozenPredictor(learner.params)
    seeds=np.arange(a.batch)+a.seed
    def reset(chunk=0):
        seeds=np.arange(a.batch)+a.seed+chunk*a.batch
        return env.reset(torch.as_tensor(seeds,device='cuda'),torch.as_tensor(heroes[(np.arange(a.batch)+chunk*a.batch)%len(heroes)],device='cuda'),
            torch.tensor([sum(1<<p for p in default_packs(int(s))) for s in seeds],device='cuda',dtype=torch.int32))
    obs=reset()
    roots=env.state.clone();selected=torch.zeros(a.batch,device='cuda',dtype=torch.bool)
    # Profile actual late-game branching decisions, not a forced menu button.
    for step in range(512):
        obs=env.observe();logits,_=predict(obs)
        eligible=(logits.softmax(-1)>.01).sum(-1)>1
        take=(~selected)&eligible&(env.metrics[:,0]>=a.probe_round)&(~env.dones)&(step>0)
        roots[take]=env.state[take];selected|=take
        env.advance(logits.argmax(-1),env.rewards,env.dones,autoreset=False)
        if step%32==31 and bool((selected|env.dones).all()):break
    roots[~selected]=env.state[~selected]
    env.state.copy_(roots)
    old=original_predict(env.observe());new=predict(env.observe())
    agreement=dict(action_agreement=float((old[0].argmax(-1)==new[0].argmax(-1)).float().mean()),
                   value_max_difference=float((old[1]-new[1]).abs().max()),
                   logit_max_difference=float((old[0]-new[0]).abs().max()))
    report=dict(checkpoint=str(checkpoint_path),checkpoint_sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),environment_profile=profile,batch=a.batch,resources=plan,frozen_predictor=a.frozen_predictor,
                predictor_agreement=agreement,branching_probe_count=int(selected.sum()),probe_round=a.probe_round,results=[])
    report['arguments']={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    report['hero_ids']=heroes.tolist()
    evaluator=None
    if a.full_evaluation:
        from sc2shop.gpu.evaluation import FullEvaluator
        evaluator=FullEvaluator(env,a.output/'environment',profile)
    for budget in map(int,a.budgets.split(',')):
        cls=ParallelSearch if a.parallel>1 else Search
        opts={'parallel':a.parallel} if a.parallel>1 else {}
        if a.method=='one_step':cls=OneStepSearch;opts={'prior_weight':a.prior_weight,'horizon':a.horizon}
        if a.compact:cls=CompactedSearch;opts.update(parallel=a.parallel,method=a.method,start_round=a.start_round)
        search=cls(env,predict,a.output/'search',simulations=budget,exploration=a.exploration,depth=a.depth,chance=a.chance,topk=a.topk,final=a.final,transition_block=a.transition_block,confidence=a.confidence,merge_outcomes=a.merge_outcomes,**opts) if budget else None
        env.state.copy_(roots)
        before=env.state.clone()
        if search:
            search.decide()
            if isinstance(search,ParallelSearch):search.inner.counter=0
            else:search.counter=0
            actions,profile_time=search.decide(timing=True)
            assert torch.equal(env.state,before),'Search changed the real worlds'
            mask=env.observe()[3]
            assert bool((mask.gather(1,actions[:,None]).squeeze(1)|env.dones).all()),'Illegal root action'
            if hasattr(search,'arrays'):
                assert bool(torch.isfinite(search.arrays['value']).all())
                assert bool((search.arrays['visits'][:,0].sum(-1)<=budget).all())
            if isinstance(search,Search):
                import ctypes as C
                search.library.search_rng_offset.restype=C.c_size_t
                search.library.search_rng_bytes.restype=C.c_size_t
                offset=search.library.search_rng_offset();size=search.library.search_rng_bytes()
                expected=actions.clone();totals=search.arrays['total'].clone()
                env.state[:,offset:offset+size].fill_(123)
                search.counter=0
                actual,_=search.decide()
                assert torch.equal(expected,actual),'Search leaked real-game RNG'
                assert torch.equal(totals,search.arrays['total']),'Search values leaked real-game RNG'
                env.state.copy_(before)
        else:
            actions=predict(env.observe())[0].argmax(-1);profile_time={}
        latencies=[]
        for _ in range(3):
            torch.cuda.synchronize();start=time.perf_counter()
            if search:actions,_=search.decide()
            else:actions=predict(env.observe())[0].argmax(-1)
            torch.cuda.synchronize();latencies.append(time.perf_counter()-start)
        individual=[]
        if a.individual_probes:
            single=fork_storage(env,1)
            one=cls(single,predict,a.output/'search',simulations=budget,exploration=a.exploration,depth=a.depth,chance=a.chance,topk=a.topk,final=a.final,transition_block=a.transition_block,confidence=a.confidence,merge_outcomes=a.merge_outcomes,**opts) if budget else None
            for index in np.arange(min(a.batch,a.individual_probes)):
                single.state.copy_(roots[index:index+1])
                if one:one.decide()
                else:predict(single.observe())
                samples=[]
                for _ in range(3):
                    torch.cuda.synchronize();start=time.perf_counter()
                    if one:one.decide()
                    else:predict(single.observe())
                    torch.cuda.synchronize();samples.append(time.perf_counter()-start)
                individual.append(float(np.median(samples)))
            del one,single
        if a.probe_only:
            row=dict(budget=budget,parallel=a.parallel,batch=a.batch,method=a.method,
                     transition_block=a.transition_block,latency_s=latencies,individual_latency_s=individual,profile_seconds=profile_time)
            report['results'].append(row)
            (a.output/'summary.json').write_text(json.dumps(report,indent=2))
            print('PROBE',json.dumps(row),flush=True)
            del search
            continue
        if search:
            if isinstance(search,ParallelSearch):search.inner.counter=0
            else:search.counter=0
        if evaluator:
            episodes=[];seconds=0.;chunk_seconds=[]
            def choose(obs):
                if not search:return predict(obs)
                action,_=search.decide(obs)
                return torch.nn.functional.one_hot(action.long(),65),torch.zeros(a.batch,device='cuda')
            for chunk in range(a.chunks):
                if search:
                    if isinstance(search,ParallelSearch):search.inner.counter=chunk*1000003
                    else:search.counter=chunk*1000003
                seeds=np.arange(a.batch)+a.seed+chunk*a.batch
                cases=(seeds,heroes[(np.arange(a.batch)+chunk*a.batch)%len(heroes)],np.array([sum(1<<p for p in default_packs(int(x))) for x in seeds]))
                rows,elapsed=evaluator.run_device(cases,choose)
                episodes.extend(rows);seconds+=elapsed['total'];chunk_seconds.append(elapsed['total'])
                print('FULL',budget,chunk,len(episodes),flush=True)
            row=dict(method=a.method,compact=a.compact,merge_outcomes=a.merge_outcomes,horizon=a.horizon,prior_weight=a.prior_weight,confidence=a.confidence,
                     budget=budget,parallel=a.parallel,exploration=a.exploration,depth=a.depth,chance=a.chance,topk=a.topk,final=a.final,
                     latency_s=latencies,individual_latency_s=individual,profile_seconds=profile_time,game_seconds=seconds,chunk_seconds=chunk_seconds,complete=len(episodes),
                     chunks=a.chunks,seed=a.seed,net_objective=[e['net_objective'] for e in episodes],
                     objective=[e['objective'] for e in episodes],final_power=[e['rounds'][15] for e in episodes],
                     rounds=[[e['rounds'][r] for r in range(1,16)] for e in episodes])
            report['results'].append(row)
            (a.output/'summary.json').write_text(json.dumps(report,indent=2))
            print('FULL RESULT',budget,float(np.mean(row['net_objective'])),seconds,flush=True)
            del search
            continue
        all_returns=[];all_power=[];all_lengths=[];all_traces=[];complete=0;seconds=0.;changed_count=0.;chunk_seconds=[]
        for chunk in range(a.chunks):
            if search:
                if isinstance(search,ParallelSearch):search.inner.counter=chunk*1000003
                else:search.counter=chunk*1000003
            obs=reset(chunk);alive=torch.ones(a.batch,device='cuda',dtype=torch.bool)
            trace=torch.zeros(a.batch,device='cuda',dtype=torch.int64)
            totals=torch.zeros(a.batch,device='cuda');power=torch.zeros_like(totals);length=torch.zeros_like(totals)
            changed=torch.zeros_like(totals);torch.cuda.synchronize();start=time.perf_counter()
            for step in range(1024):
                obs=env.observe()
                if search:
                    actions,_=search.decide(obs);greedy=search.policy_actions
                else:actions=greedy=predict(obs)[0].argmax(-1)
                if a.trace_actions:trace=torch.where(alive,trace*1000003+actions,trace)
                changed+=(actions!=greedy)&alive
                length+=alive
                env.advance(actions,env.rewards,env.dones,autoreset=False)
                totals+=env.rewards*alive
                ended=alive&env.dones;power[ended]=env.metrics[ended,1];alive&=~env.dones
                if step%64==63:
                    print('budget',budget,'chunk',chunk,'step',step+1,'unfinished',int(alive.sum()),flush=True)
                if (a.batch<=8 or step%64==63) and not bool(alive.any()):break
            torch.cuda.synchronize();elapsed=time.perf_counter()-start;seconds+=elapsed;chunk_seconds.append(elapsed)
            all_returns.append(totals);all_power.append(power);all_lengths.append(length);all_traces.append(trace)
            complete+=int((~alive).sum());changed_count+=float(changed.sum())
        totals=torch.cat(all_returns);power=torch.cat(all_power);length=torch.cat(all_lengths)
        row=dict(method=a.method,compact=a.compact,merge_outcomes=a.merge_outcomes,horizon=a.horizon,prior_weight=a.prior_weight,confidence=a.confidence,transition_block=a.transition_block,budget=budget,parallel=a.parallel,exploration=a.exploration,leaf_budget=(a.topk*a.chance*a.horizon if a.method=='one_step' and budget else budget*a.parallel),depth=a.depth,chance=a.chance,topk=a.topk,final=a.final,
                 latency_s=latencies,individual_latency_s=individual,profile_seconds=profile_time,game_seconds=seconds,chunk_seconds=chunk_seconds,complete=complete,chunks=a.chunks,seed=a.seed,
                 returns=totals.cpu().tolist(),final_power=power.cpu().tolist(),lengths=length.cpu().tolist(),
                 action_hashes=torch.cat(all_traces).cpu().tolist() if a.trace_actions else None,
                 changed_fraction=float(changed_count/length.sum()))
        report['results'].append(row)
        (a.output/'summary.json').write_text(json.dumps(report,indent=2))
        print('RESULT',json.dumps({k:v for k,v in row.items() if k not in ('returns','final_power','lengths','action_hashes')}),
              'return',float(totals.mean()),'power',float(power.mean()),flush=True)
        del search
    print('COMPLETE',flush=True)


if __name__=='__main__':main()
