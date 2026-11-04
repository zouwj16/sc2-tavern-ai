"""GPU-resident batched stochastic PUCT with JAX policy/value leaf evaluation.

Hypothetical transitions use independent RNG; real game worlds are never mutated.
Worlds and tree statistics stay on CUDA throughout a decision.
"""
import ctypes as C
from pathlib import Path
import subprocess
import hashlib


def search_library(environment, build_directory):
    """Compile once per environment ABI/source/GPU architecture."""
    import torch
    from . import runtime
    folder=Path(build_directory);folder.mkdir(parents=True,exist_ok=True)
    header=environment.metadata.header
    (folder/'generated_tables.h').write_text(header)
    source=Path(__file__).with_suffix('.cu')
    runtime_folder=Path(runtime.__file__).parent
    architecture=runtime.cuda_arch(environment.state.device)
    digest=hashlib.sha256(source.read_bytes()+header.encode()+architecture.encode())
    for path in sorted(runtime_folder.glob('*.cuh')):digest.update(path.read_bytes())
    library=folder/f'search-{digest.hexdigest()[:20]}.so'
    if not library.exists():
        subprocess.run([runtime.NVCC,'-O3','--use_fast_math','-std=c++17',
                        '-arch='+architecture,'-shared','-Xcompiler','-fPIC','-I',str(folder),
                        '-I',str(source.parent),'-I',str(runtime_folder),str(source),'-o',str(library)],check=True)
    return C.CDLL(str(library))


def fork_storage(environment, batch=None):
    import torch
    from .runtime import DeviceStorage
    work=object.__new__(DeviceStorage)
    work.__dict__=dict(environment.__dict__)
    work.batch=environment.batch if batch is None else batch
    work.state=torch.empty((work.batch,environment.state_bytes),device=environment.state.device,dtype=torch.uint8)
    work.observation=work.allocate_observation()
    work.rewards=torch.empty(work.batch,device=work.state.device)
    work.dones=torch.empty(work.batch,device=work.state.device,dtype=torch.bool)
    work.metrics=torch.empty((work.batch,8),device=work.state.device)
    work.unknown_units=torch.zeros_like(environment.unknown_units)
    return work


def tune_transition(work, build_directory, block):
    """Reuse environment transition code with more SMs active for small batches."""
    if block==0:return
    from . import runtime
    import os,fcntl,torch
    folder=Path(build_directory);source=Path(__file__).with_name('search_transition.cu')
    compiler=Path(runtime.NVCC).resolve()
    architecture=runtime.cuda_arch(work.state.device)
    digest=hashlib.sha256(source.read_bytes()+work.metadata.header.encode())
    for p in sorted(Path(runtime.__file__).parent.iterdir()):
        if p.suffix in ('.cu','.cuh'):digest.update(p.read_bytes())
    digest.update(f'{compiler}:{compiler.stat().st_mtime_ns}:O3,fast-math,c++17,{architecture},fPIC'.encode())
    cache=Path(os.environ.get('SC2_GPU_KERNEL_CACHE',folder))/'search-transition'
    cache.mkdir(parents=True,exist_ok=True)
    key=digest.hexdigest();library=cache/(key+'.so')
    with (cache/(key+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not library.exists():
            temporary=library.with_suffix('.tmp.so')
            subprocess.run([str(compiler),'-O3','--use_fast_math','-std=c++17','-arch='+architecture,
                '-shared','-Xcompiler','-fPIC','-I',str(folder),'-I',str(Path(runtime.__file__).parent),
                str(source),'-o',str(temporary)],check=True)
            temporary.replace(library)
    lib=C.CDLL(str(library))
    from .runtime import StaticTables,TrainingRules
    lib.search_step_batch.argtypes=[C.c_void_p,C.POINTER(StaticTables),C.POINTER(TrainingRules)]+[C.c_void_p]*4+[C.c_int,C.c_int,C.c_void_p]
    def advance(actions,rewards,dones,*,autoreset=False):
        lib.search_step_batch(work.state.data_ptr(),C.byref(work.arguments),C.byref(work.rules),
            actions.data_ptr(),rewards.data_ptr(),dones.data_ptr(),work.metrics.data_ptr(),work.batch,block,work.stream())
    work.advance=advance


class SearchArguments(C.Structure):
    _fields_ = [(name, C.c_void_p) for name in (
        'prior', 'value', 'reward', 'total', 'visits', 'node_visits', 'children',
        'outcomes', 'path', 'path_action', 'length', 'leaf', 'fresh', 'action', 'terminal')]
    _fields_ += [('roots',C.c_void_p),('root_ids',C.c_void_p)]
    _fields_ += [(name, C.c_int) for name in ('batch', 'nodes', 'depth', 'chance', 'topk')]
    _fields_ += [('exploration', C.c_float), ('floor', C.c_float), ('confidence',C.c_float), ('seed', C.c_ulonglong)]


class Search:
    def __init__(self, environment, predict, build_directory, *, simulations=16,
                 depth=4, chance=2, topk=5, prior_floor=.01, exploration=1.5,
                 final='visits', seed=27104017, transition_block=0, confidence=1.01, merge_outcomes=False):
        import torch
        if simulations < 1 or depth < 1 or chance < 1 or not 1 <= topk <= 65:
            raise ValueError('Invalid search budget')
        self.env, self.predict = environment, predict
        self.simulations, self.final = simulations, final
        self.merge_outcomes=merge_outcomes
        self.counter, self.seed = 0, seed
        folder=Path(build_directory)
        self.library=search_library(environment,folder)
        prefix = [C.POINTER(SearchArguments)]
        self.library.search_init.argtypes = prefix+[C.c_void_p]*4+[C.c_int,C.c_void_p]
        for name in ('search_select','search_backup'):
            getattr(self.library,name).argtypes = prefix+[C.c_void_p]*2+[C.c_int,C.c_void_p]
        self.library.search_action.argtypes = prefix+[C.c_void_p,C.c_int,C.c_void_p]
        self.library.search_merge.argtypes = prefix+[C.c_void_p]*4
        # Static scoring tables are shared, scratch worlds and observations are private.
        self.work = fork_storage(environment)
        tune_transition(self.work,folder,transition_block)
        b,n = environment.batch,simulations+1
        self.worlds = torch.empty((b,n,environment.state_bytes),device='cuda',dtype=torch.uint8)
        shapes = dict(prior=(b,n,65),value=(b,n),reward=(b,n),total=(b,n,65),
                      visits=(b,n,65),node_visits=(b,n),children=(b,n,65,chance),
                      outcomes=(b,n,65),path=(b,depth),path_action=(b,depth),length=(b,),leaf=(b,),fresh=(b,),action=(b,),terminal=(b,n))
        floats={'prior','value','reward','total'}
        self.arrays={k:torch.empty(s,device='cuda',dtype=torch.float32 if k in floats else torch.bool if k=='terminal' else torch.int32) for k,s in shapes.items()}
        self.root_ids=torch.arange(b,device='cuda',dtype=torch.int64)
        self.args=SearchArguments(*(self.arrays[k].data_ptr() for k in shapes),environment.state.data_ptr(),self.root_ids.data_ptr(),b,n,depth,chance,topk,exploration,prior_floor,confidence,seed)
        self.actions=torch.empty(b,device='cuda',dtype=torch.int32)

    def decide(self, observation=None, *, timing=False, root_output=None):
        import torch
        import time
        self.counter += 1
        self.args.seed=self.seed+self.counter*1000003
        stream=self.env.stream()
        measured={}
        def mark(label,start):
            if timing:
                torch.cuda.synchronize();measured[label]=measured.get(label,0)+time.perf_counter()-start
            return time.perf_counter()
        if timing:torch.cuda.synchronize()
        tick=time.perf_counter()
        for key in ('prior','value','reward','total','visits','node_visits','outcomes','terminal'):
            self.arrays[key].zero_()
        self.worlds[:,0].copy_(self.env.state)
        self.arrays['fresh'].zero_()
        tick=mark('reset',tick)
        logits,value=self.predict(self.env.observe() if observation is None else observation) if root_output is None else root_output
        self.policy_actions=logits.argmax(-1)
        probabilities=logits.softmax(-1).contiguous();value=value.contiguous()
        tick=mark('root_network',tick)
        self.library.search_init(C.byref(self.args),probabilities.data_ptr(),value.data_ptr(),0,0,0,stream)
        tick=mark('tree',tick)
        if self.env.batch<=8 and bool(((self.arrays['prior'][:,0]>0).sum(-1)<=1).all()):
            return self.policy_actions,measured
        for simulation in range(self.simulations):
            self.library.search_select(C.byref(self.args),self.worlds.data_ptr(),self.work.state.data_ptr(),simulation,stream)
            tick=mark('selection_copy',tick)
            self.work.advance(self.arrays['action'].long(),self.work.rewards,self.work.dones,autoreset=False)
            tick=mark('environment',tick)
            if self.merge_outcomes:self.library.search_merge(C.byref(self.args),self.worlds.data_ptr(),self.work.state.data_ptr(),self.work.rewards.data_ptr(),stream)
            tick=mark('merge',tick)
            observation=self.work.observe()
            tick=mark('observation',tick)
            logits,value=self.predict(observation)
            probabilities=logits.softmax(-1).contiguous();value=value.contiguous()
            tick=mark('leaf_network',tick)
            self.library.search_init(C.byref(self.args),probabilities.data_ptr(),value.data_ptr(),self.work.rewards.data_ptr(),self.work.dones.data_ptr(),simulation+1,stream)
            self.library.search_backup(C.byref(self.args),self.worlds.data_ptr(),self.work.state.data_ptr(),simulation,stream)
            tick=mark('backup',tick)
        self.library.search_action(C.byref(self.args),self.actions.data_ptr(),int(self.final=='q'),stream)
        tick=mark('selection_final',tick)
        return self.actions.long(),measured


class ParallelSearch:
    """Independent stochastic trees per root, pooled by edge visits/value.

This trades within-tree sequential depth for wider batched inference. It does
not pretend the independent trees are one sequential PUCT tree.
"""
    def __init__(self,environment,predict,build_directory,*,parallel=4,**options):
        self.env,self.parallel=environment,parallel
        self.expanded=fork_storage(environment,environment.batch*parallel)
        self.inner=Search(self.expanded,predict,build_directory,**options)
        self.arrays=self.inner.arrays

    def decide(self,observation=None,*,timing=False,root_output=None):
        import torch
        if root_output is not None:root_output=tuple(x.repeat_interleave(self.parallel,dim=0) for x in root_output)
        self.expanded.state.view(self.env.batch,self.parallel,-1).copy_(self.env.state[:,None])
        _,measured=self.inner.decide(timing=timing,root_output=root_output)
        self.policy_actions=self.inner.policy_actions.view(self.env.batch,self.parallel)[:,0]
        visits=self.arrays['visits'][:,0].view(self.env.batch,self.parallel,65).sum(1)
        total=self.arrays['total'][:,0].view(self.env.batch,self.parallel,65).sum(1)
        prior=self.arrays['prior'][:,0].view(self.env.batch,self.parallel,65).mean(1)
        if self.inner.final=='q':
            score=torch.where(visits>0,total/visits.clamp_min(1),torch.full_like(total,-1e30))
            score=torch.where((visits.sum(-1)==0)[:,None],prior,score)
        else:score=visits.float()+prior*.0001
        return score.argmax(-1),measured


class OneStepSearch:
    """Full root-action screening in one wide leaf batch, with prior penalty."""
    def __init__(self,environment,predict,build_directory,*,topk=5,chance=4,prior_weight=.1,transition_block=0,horizon=1,**unused):
        self.library=search_library(environment,build_directory)
        self.env,self.predict=environment,predict
        self.topk,self.chance,self.prior_weight=topk,chance,prior_weight
        self.horizon=horizon
        self.work=fork_storage(environment,environment.batch*topk*chance)
        tune_transition(self.work,build_directory,transition_block)
        self.counter=0
        import torch
        self.root_ids=torch.arange(environment.batch,device=environment.state.device,dtype=torch.int64)
        self.library.search_reseed.argtypes=[C.c_void_p,C.c_int,C.c_int,C.c_void_p,C.c_ulonglong,C.c_void_p]

    def decide(self,observation=None,*,timing=False,root_output=None):
        import torch,time
        times={}
        def mark(k,t):
            if timing:torch.cuda.synchronize();times[k]=times.get(k,0)+time.perf_counter()-t
            return time.perf_counter()
        if timing:torch.cuda.synchronize()
        tick=time.perf_counter();self.counter+=1
        logits,_=self.predict(self.env.observe() if observation is None else observation) if root_output is None else root_output
        self.policy_actions=logits.argmax(-1)
        lp=logits.log_softmax(-1)
        priors,actions=lp.topk(self.topk,dim=-1)
        legal=priors>-1e8
        actions=torch.where(legal,actions,self.policy_actions[:,None])
        tick=mark('root_network',tick)
        self.work.state.view(self.env.batch,self.topk*self.chance,-1).copy_(self.env.state[:,None])
        self.library.search_reseed(self.work.state.data_ptr(),self.work.batch,self.topk*self.chance,self.root_ids.data_ptr(),27104017+self.counter*1000003,self.env.stream())
        tick=mark('selection_copy',tick)
        leaf_actions=actions[:,:,None].expand(-1,-1,self.chance).reshape(-1).contiguous()
        rewards=torch.zeros(self.work.batch,device=self.work.state.device)
        for step in range(self.horizon or 1024):
            self.work.advance(leaf_actions,self.work.rewards,self.work.dones,autoreset=False)
            rewards+=self.work.rewards
            tick=mark('environment',tick)
            obs=self.work.observe();tick=mark('observation',tick)
            logits,value=self.predict(obs)
            leaf_actions=logits.argmax(-1)
            tick=mark('leaf_network',tick)
            if not self.horizon and step%16==15 and bool(self.work.dones.all()):break
        q=(rewards+value*(~self.work.dones)).view(self.env.batch,self.topk,self.chance).mean(-1)
        score=(q+self.prior_weight*priors).masked_fill(~legal,-1e30)
        choice=actions.gather(1,score.argmax(-1)[:,None]).squeeze(1)
        tick=mark('selection_final',tick)
        return choice,times


class CompactedSearch:
    """Bucket active roots; keep original root identities for hypothetical RNG."""
    def __init__(self,environment,predict,build_directory,*,parallel=4,method='mcts',start_round=1,**options):
        self.method=method
        self.start_round=start_round
        self.env,self.predict,self.parallel=environment,predict,parallel
        self.folder,self.options=Path(build_directory),options
        self.cache={};self.counter=0
        self.library=search_library(environment,build_directory)
        self.library.search_done_offset.restype=C.c_size_t
        self.done_column=self.library.search_done_offset()//4
        self.library.search_round_offset.restype=C.c_size_t
        self.round_column=self.library.search_round_offset()//4

    def decide(self,observation=None,*,timing=False):
        import torch,time
        if timing:torch.cuda.synchronize()
        start=time.perf_counter();self.counter+=1
        logits,value=self.predict(self.env.observe() if observation is None else observation)
        self.policy_actions=logits.argmax(-1)
        probability=logits.softmax(-1)
        active=((logits>-1e8).sum(-1)>1) if self.method=='one_step' else ((probability>=self.options.get('prior_floor',.01)).sum(-1)>1)
        active&=probability.max(-1).values<self.options.get('confidence',1.01)
        active&=self.env.state.view(torch.int32)[:,self.done_column]==0
        if self.start_round>1:active&=self.env.state.view(torch.int32)[:,self.round_column]>=self.start_round
        indices=active.nonzero().flatten();count=indices.numel()
        if not count:return self.policy_actions,{}
        capacity=max(16,1<<(count-1).bit_length())
        if capacity not in self.cache:
            work=fork_storage(self.env,capacity)
            engine=(OneStepSearch(work,self.predict,self.folder,**self.options) if self.method=='one_step' else
                    ParallelSearch(work,self.predict,self.folder,parallel=self.parallel,**self.options))
            self.cache[capacity]=(work,engine)
        work,engine=self.cache[capacity]
        work.state[:count].copy_(self.env.state[indices])
        if count<capacity:
            work.state[count:].copy_(self.env.state[indices[-1]])
            work.state.view(torch.int32)[count:,self.done_column]=1
        if self.method=='one_step':
            engine.root_ids[:count]=indices;engine.root_ids[count:]=0
            engine.counter=self.counter-1
        else:
            keys=engine.inner.root_ids.view(capacity,self.parallel)
            keys[:count]=indices[:,None]*self.parallel+torch.arange(self.parallel,device=indices.device)
            keys[count:]=0;engine.inner.counter=self.counter-1
        root_logits=torch.empty((capacity,65),device=logits.device,dtype=logits.dtype)
        root_value=torch.zeros(capacity,device=value.device,dtype=value.dtype)
        root_logits[:count]=logits[indices];root_value[:count]=value[indices]
        root_logits[count:]=logits[indices[-1]]
        if timing:torch.cuda.synchronize()
        preparation=time.perf_counter()-start
        chosen,measured=engine.decide(timing=timing,root_output=(root_logits,root_value))
        output=self.policy_actions.clone();output[indices]=chosen[:count]
        if timing:measured['compaction_root_network']=preparation
        return output,measured
