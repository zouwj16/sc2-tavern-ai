"""Preallocated GPU rollout and one-pass, broad-coverage supervised learning."""
import time


class DistillationCycle:
    def __init__(self,env,router,learner,rollout,minibatch,capacity=524288,*,balanced=False,recent_fraction=0.,replay_mode='reservoir',replay_decisions_only=False,history_root=None,history_max_bytes=0,history_cache_bytes=128*2**30,collection_rollouts=1,learning_passes=1):
        import torch
        from .distillation_replay import DeviceReplay
        self.env,self.router,self.learner=env,router,learner
        self.rollout,self.minibatch=rollout,minibatch
        if not isinstance(collection_rollouts,int) or collection_rollouts<1:
            raise ValueError('Collection rollouts must be a positive integer')
        self.collection_rollouts=collection_rollouts
        if not isinstance(learning_passes,int) or learning_passes<1:
            raise ValueError('Learning passes must be a positive integer')
        # Each pass draws a fresh replay batch of one rollout's size; updates are
        # optimizer-step limited, so extra passes trade little freshness for speed.
        self.learning_passes=learning_passes
        if replay_mode=='full-history':
            if not balanced or recent_fraction or history_root is None:
                raise ValueError('Full history requires balanced decisions and its own history directory')
            from .distillation_history import FullHistoryReplay
            self.replay=FullHistoryReplay(history_root,history_max_bytes,cache_bytes=history_cache_bytes)
        elif balanced:
            from .distillation_sampling import DecisionReplay
            self.replay=DecisionReplay(capacity,recent_fraction,mode=replay_mode)
        else:self.replay=DeviceReplay(capacity,mode=replay_mode,decision_only=replay_decisions_only)
        self.observations=env.allocate_observation((rollout,))
        self.logits=torch.empty((rollout,env.batch,self.observations[3].shape[-1]),device=env.state.device)
        self.values=torch.empty((rollout,env.batch),device=env.state.device)
        self.rows=env.batch*rollout
        self.fixed_diagnostics=None
        self.learning_cycles=0
        if self.rows%minibatch:raise ValueError('Rollout rows must divide into full minibatches')
        if self.rows>capacity:raise ValueError('Reservoir must fit the first fresh teacher rollout')

    def compile(self):
        """Compile shapes without executing an Adam update or consuming training RNG."""
        import torch
        import jax
        data=tuple(jax.dlpack.from_dlpack(x.flatten(0,1)) for x in (*self.observations,self.logits,self.values))
        indices=jax.dlpack.from_dlpack(torch.empty((self.rows//self.minibatch,self.minibatch),dtype=torch.int64,device=self.env.state.device))
        learner=self.learner
        started=time.perf_counter()
        learner.update.lower(learner.params,learner.m,learner.v,learner.step,data,indices,
                             learner.hyper,learner.reference_params,learner.target_kl).compile()
        return time.perf_counter()-started

    def collect(self,teacher_actor):
        import torch
        import jax
        for i in range(self.rollout):
            obs=tuple(x[i] for x in self.observations)
            self.env.observe(obs)
            logits,values=self.router(obs)
            self.logits[i].copy_(logits);self.values[i].copy_(values)
            if teacher_actor:actor=logits
            else:
                predicted=self.learner.predict(self.learner.params,*(jax.dlpack.from_dlpack(x) for x in obs))
                actor=torch.utils.dlpack.from_dlpack(predicted[0])
            actions=torch.multinomial(actor.softmax(-1),1).squeeze(-1)
            self.env.advance(actions,self.env.rewards,self.env.dones)
        torch.cuda.synchronize()
        self.replay.add(tuple(x.flatten(0,1) for x in (*self.observations,self.logits,self.values)),teacher_actor)
        if self.fixed_diagnostics is None:
            # The first rollout starts from the same saved worlds/RNG in every arm.
            # Hold it out of diagnostic resampling; no RNG is consumed here.
            self.fixed_diagnostics=tuple(jax.dlpack.from_dlpack(x.flatten(0,1)[:8192].clone())
                for x in (*self.observations,self.logits,self.values))
            self.fixed_initial={k:float(v) for k,v in self.learner.diagnose(self.learner.params,self.fixed_diagnostics).items()}
            self.fixed_initial['supervised_loss']=float(self.learner.initial_objective(self.learner.params,self.fixed_diagnostics))

    def step(self,teacher_actor,*,collect_only=False):
        import torch
        import jax
        started=time.perf_counter()
        repetitions=1 if collect_only else self.collection_rollouts
        retained=0
        for i in range(repetitions):
            actor=teacher_actor if i%2==0 else not teacher_actor
            self.collect(actor)
            retained+=(self.replay.teacher if actor else self.replay.correction).last_added
        torch.cuda.synchronize()
        sampled=time.perf_counter()
        if collect_only:
            return dict(sampling_seconds=sampled-started,teacher_rows=len(self.replay.teacher),correction_rows=len(self.replay.correction))
        replay_seconds=learning_seconds=0.
        sampling_passes=[]
        for _ in range(self.learning_passes):
            began=time.perf_counter()
            batch=self.replay.sample(self.rows)
            sampling_passes.append(dict(getattr(self.replay,'last_sample',{})))
            # All sampled rows participate once per pass; shuffle teacher/correction rows together.
            indices=torch.randperm(self.rows,device=self.env.state.device).reshape(-1,self.minibatch)
            data=tuple(jax.dlpack.from_dlpack(x) for x in batch)
            torch.cuda.synchronize()
            prepared=time.perf_counter()
            loss=self.learner.learn(data,jax.dlpack.from_dlpack(indices));loss.block_until_ready()
            finished=time.perf_counter()
            replay_seconds+=prepared-began;learning_seconds+=finished-prepared
        self.learning_cycles+=1
        diagnostic={}
        if self.learning_cycles==1 or self.learning_cycles%16==0:
            subset=tuple(x[::max(1,self.rows//8192)] for x in batch)
            current=self.learner.diagnose(self.learner.params,tuple(jax.dlpack.from_dlpack(x.contiguous()) for x in subset))
            fixed=self.learner.diagnose(self.learner.params,self.fixed_diagnostics)
            diagnostic={**{'sample_'+k:float(v) for k,v in current.items()},
                        **{'fixed_'+k:float(v) for k,v in fixed.items()}}
        return dict(supervised_loss=float(loss),sampling_seconds=sampled-started,
            replay_seconds=replay_seconds,learning_seconds=learning_seconds,
            cycle_seconds=finished-started,optimizer_updates=self.learning_passes*self.rows//self.minibatch,
            optimizer_samples=self.learning_passes*self.rows,unique_training_rows=self.rows,
            sample_reuse=self.learning_passes*self.rows/(self.rows*repetitions),learning_passes=self.learning_passes,
            collected_rows=self.rows*repetitions,collection_rollouts=repetitions,
            samples_per_second=self.rows*repetitions/(finished-started),sampling_samples_per_second=self.rows*repetitions/(sampled-started),
            optimizer_samples_per_second=self.learning_passes*self.rows/learning_seconds,
            teacher_history_rows=self.replay.teacher.seen,correction_history_rows=self.replay.correction.seen,
            teacher_reservoir_rows=len(self.replay.teacher),correction_rows=len(self.replay.correction),
            newly_retained_rows=retained,
            sampling_composition=getattr(self.replay,'last_sample',{}),sampling_passes=sampling_passes,**diagnostic)
