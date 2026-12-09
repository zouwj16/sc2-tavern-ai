"""Time-budgeted CUDA/JAX PPO; sampling, optimization and resident evaluation share one GPU."""
import hashlib,json,os,socket,time
from pathlib import Path

from sc2shop.rl.monitoring import atomic_json,append_json

# Profile intervals; live control may change them while training.
INTERVALS=('evaluation_seconds','checkpoint_seconds','log_seconds')


def load(path):
    import torch
    return torch.load(path,map_location='cpu',weights_only=False)


def save(path,checkpoint):
    import torch
    temporary=path.with_suffix('.tmp');torch.save(checkpoint,temporary);temporary.replace(path)


def next_evaluation_id(folder):
    """Continue request ids, and so evaluation seeds, after every earlier record of this run."""
    ids=[-1]
    for pattern in ('eval_results/*.json','final_results/*.json','resume-*/eval_results/*.json','resume-*/final_results/*.json'):
        for path in folder.glob(pattern):
            suite=json.loads(path.read_text('utf8')).get('suite_id','')
            if suite.startswith('cuda-rl-'):ids.append(int(suite[len('cuda-rl-'):]))
    return max(ids)+1


def build_trainer(config,profile,env):
    from .jax_training import trainer_class
    architecture=config.get('architecture',{})
    kind=architecture.get('kind','')
    return trainer_class()(env,jax_actor=True,width=config['width'],rollout=config['rollout'],minibatch=config['minibatch'],
        epochs=config['epochs'],lr=profile['lr'],entropy=profile['entropy'],clip=profile['clip'],lam=profile['gae_lambda'],
        hierarchical_entropy=profile.get('hierarchical_entropy',True),detach_critic=config.get('detach_critic',False),
        reference_enabled=bool(profile.get('reference_kl_coef',0)),
        reference_stride=config.get('reference_stride',1),microbatch=config.get('microbatch',0),
        network=kind[4:] if kind.startswith('gpu-entity') else 'mlp',token_width=architecture.get('token_width',64),
        hero_count=architecture.get('hero_count',64),ffn_width=architecture.get('ffn_width'),local_head_width=architecture.get('local_head_width'))


def verify_resume(trainer,initial,folder,deadline):
    """Fail unless parameters, Adam, worlds and RNG all match the saved checkpoint."""
    import torch
    same=lambda x,y: all(same(x[k],y[k]) for k in x) if isinstance(x,dict) else torch.equal(x.cpu(),y.cpu())
    audit=dict(parameters_and_adam_equal=same(trainer.learner.checkpoint(),initial['jax_learner']),
        worlds_equal=torch.equal(trainer.env.state.cpu(),initial['worlds']),
        torch_rng_equal=torch.equal(torch.get_rng_state(),initial['torch_rng']),
        cuda_rng_equal=torch.equal(torch.cuda.get_rng_state(),initial['cuda_rng']),
        update=trainer.updates,steps=trainer.steps,deadline=deadline)
    atomic_json(folder/'resume_verification.json',audit)
    if not all(audit[k] for k in ('parameters_and_adam_equal','worlds_equal','torch_rng_equal','cuda_rng_equal')):
        raise ValueError('Full CUDA PPO checkpoint restoration differs')


def run(runtime,config):
    from .update_budget import UpdateBudget
    budget=UpdateBudget(config) if config.get('max_updates') is not None else None
    os.environ['CUDA_VISIBLE_DEVICES']=config['learner_gpu']
    os.sched_setaffinity(0,set(config['learner_cpus']))
    import torch
    torch.set_num_threads(len(config['learner_cpus']))
    import jax
    import numpy as np
    from sc2shop import runs
    from sc2shop.native.rules import default_packs,load_rules
    from .model_labels import rl_label
    from .rule_metadata import snapshot as rule_snapshot
    from .runtime import DeviceStorage
    from .evaluation import device_options
    from .live_control import LiveControl
    from .checkpoint_writer import CheckpointWriter
    from .structured_policy import action_kinds
    from .schedules import learning_rate, entropy_coefficient, reference_coefficient as scheduled_reference
    from .hero_scope import balanced_heroes
    from sc2shop.rl.evaluation_scope import initialize as initialize_scope
    root=Path(config['root']);folder=root/config['storage_root']/config['run_name']
    detail=rl_label(config.get('architecture',{}),config['environment'],config['epochs'],config.get('online_exit'))
    run_budget=({'env_steps':budget.total*config['batch']*config['rollout']} if budget else {'hours':config['hours']})
    display={'purpose':'强化学习','detail':detail}
    if folder.name.startswith('hero-') and config['environment'].get('hero'):
        display['target']=config['environment']['hero']
    runs.register(folder,'ppo',budget=run_budget,display=display)
    (folder/'logs').mkdir(exist_ok=True)
    resumed=config.get('resume_checkpoint')
    stage=bool(config.get('stage_continuation')) and not resumed
    initial=load(resumed or runtime/'initialization.pt')
    profile=initial.get('applied_profile',config['environment']) if resumed else config['environment']
    profile=dict(profile)
    profile.pop('evaluation_service_dir',None)
    if resumed and 'resume_entropy' in config:
        profile=dict(profile,entropy=config['resume_entropy'],entropy_final=config['resume_entropy'])
    from .hero_scope import validate_model_scope
    validate_model_scope(initial['model'],profile)
    initialize_scope(folder,profile)
    for key in INTERVALS:profile.setdefault(key,config[key])
    atomic_json(folder/'config.json',dict(profile,backend='cuda-jax-ppo',training_kind='ppo'))
    atomic_json(folder/'gpu_rule_metadata.json',rule_snapshot(profile,load_rules()))
    atomic_json(folder/'gpu_config.json',config)
    atomic_json(folder/'launch.json',dict(runtime=str(runtime),
        initialization='full-PPO-resume' if resumed else 'full-PPO-new-stage' if stage else 'distilled-policy-weights-only',origin=config['origin'],
        separate_curve=bool(config.get('stage_continuation')),initial_steps=config.get('initial_steps',0),initial_update=config.get('initial_update',0)))
    torch.manual_seed(config['seed'])
    env=DeviceStorage(config['batch'],root/'cache'/folder.name/'kernels',
        pool_copies=profile['live_rules_effective']['pool_copies'],training=True,**device_options(profile))
    if config.get('scenario_reset'):
        from .scenarios import ScenarioReset
        spec=config['scenario_reset']
        env.scenario_reset=ScenarioReset(env,spec['bank'],spec['sha256'],spec['probability'],spec.get('cache_size',1024))
    seeds=np.arange(env.batch,dtype=np.int64)+config['seed']
    env.reset(torch.as_tensor(seeds,device='cuda'),torch.tensor(balanced_heroes(profile,env.batch),device='cuda',dtype=torch.int32),
        torch.tensor([sum(1<<p for p in default_packs(int(s))) for s in seeds],device='cuda',dtype=torch.int32))
    trainer=build_trainer(config,profile,env)
    learner=trainer.learner
    if resumed or stage:
        trainer.restore(initial)
        verify_resume(trainer,initial,folder,config.get('deadline'))
    else:
        trainer.model.load_state_dict(initial['model'],strict=True)
        learner.restore({'params':initial['model']})
        if learner.reference_enabled:learner.reference_params=learner.params
    saved_control=initial.get('gpu_live_control') if resumed else None
    if stage:
        # New phase uses its explicit profile, not the source's stop/deadline override.
        # Exact full-state restoration was checked before rebasing reward potential.
        env.rebase_reward()
        atomic_json(folder/'stage_verification.json',dict(passed=True,source=config['origin'],
            model_adam_worlds_rng_restored=True,reward_potential_rebased=True,
            initial_update=trainer.updates,initial_steps=trainer.steps,source_training_seconds=initial['training_seconds']))
    offset=initial['training_seconds'] if resumed else 0.
    controls=LiveControl(folder,profile,trainer,saved_control,training_seconds=offset)
    if resumed and config.get('rebase_reward_on_resume'):
        # Full state equality was verified above. Only cached reward potential
        # is recomputed after code migration and final live rules are installed.
        env.rebase_reward()
        atomic_json(folder/'reward_migration_verification.json',dict(
            source_checkpoint=resumed,update=trainer.updates,steps=trainer.steps,
            reward_potential_rebased=True,deadline=config.get('deadline')))
    architecture=dict(config.get('architecture',dict(kind='gpu-compact-mlp',width=config['width'])),
                      parameters=sum(p.numel() for p in trainer.model.parameters()))
    warming=initial.get('value_warmup',False) if resumed or stage else bool(config.get('value_warmup',False))
    warmup_streak=initial.get('warmup_streak',0);warmup_episodes=initial.get('warmup_episodes',0)
    if not resumed:atomic_json(folder/'initialization.json',dict(origin=config['origin'],parameters=architecture['parameters'],
        weights_equal=all(torch.equal(v.detach().cpu(),initial['model'][k]) for k,v in trainer.model.state_dict().items()),
        optimizer='restored PPO Adam' if stage else 'new PPO Adam',worlds='restored CUDA episodes; reward potential rebased' if stage else 'new CUDA episodes'))
    clock=time.perf_counter()-offset;duration=config['hours']*3600;stopped_at=None
    deadline=config.get('deadline',None if budget else time.time()+duration)
    if resumed and not budget and 'resume_total_training_seconds' in config:
        from .training_budget import activate
        deadline=activate(folder,config,offset)
        controls.sync(force=True,training_seconds=offset)
    interrupted=False
    elapsed=lambda:(time.perf_counter() if stopped_at is None else stopped_at)-clock
    def policy_checkpoint():
        return dict(model={k:torch.utils.dlpack.from_dlpack(v).cpu() for k,v in learner.params.items()},
            architecture=architecture,update=trainer.updates,steps=trainer.steps,training_seconds=elapsed(),
            **({k:initial[k] for k in ('router_scales',) if k in initial}))
    def evaluation_metadata():
        return dict(architecture=architecture,update=trainer.updates,steps=trainer.steps,training_seconds=elapsed())
    def status(phase,**fields):
        atomic_json(folder/'status.json',dict(phase=phase,heartbeat=time.time(),pid=os.getpid(),host=socket.gethostname(),update=trainer.updates,steps=trainer.steps,
            training_seconds=elapsed(),seconds=elapsed(),training_kind='ppo',parameters=architecture['parameters'],
            target_training_seconds=None if budget else config.get('resume_total_training_seconds',duration),deadline=deadline,policy_frozen=warming,
            budget_mode='updates' if budget else 'seconds',target_updates=budget.total if budget else None,**fields))
    writer=CheckpointWriter() if config.get('async_checkpoints',False) else None
    from .fault_recorder import FaultRecorder
    recorder=FaultRecorder(folder,config.get('fault_capture','boundary'),identity=dict(
        runtime=str(runtime),runtime_seal_sha256=hashlib.sha256((runtime/'RUNTIME.json').read_bytes()).hexdigest(),
        learner_gpu=config['learner_gpu'],batch=config['batch'],rollout=config['rollout']))
    trainer.fault_recorder=recorder
    def full_checkpoint(device_worlds):
        checkpoint=trainer.checkpoint(device_worlds=device_worlds)
        checkpoint.update(update=trainer.updates,architecture=architecture,training_seconds=elapsed(),origin=config['origin'],
                          value_warmup=warming,warmup_streak=warmup_streak,warmup_episodes=warmup_episodes,
                          gpu_live_control=controls.state(),applied_profile=profile)
        if 'router_scales' in initial:checkpoint['router_scales']=initial['router_scales']
        return checkpoint
    def save_full():
        with recorder.operation('checkpoint.save'):
            checkpoint=full_checkpoint(writer is not None)
            if writer:writer.save(folder/'latest.pt',checkpoint)
            else:save(folder/'latest.pt',checkpoint)
    def evaluate(params,metadata,*args):
        recorder.event('evaluation',update=metadata['update'],role=args[0] if args else 'development',
                       next_request_id=evaluator.request_id+1)
        with recorder.operation('evaluation',evaluation_update=metadata['update']):
            return evaluator.evaluate(params,metadata,*args)
    if not resumed:save(folder/'initial.pt',policy_checkpoint())
    from .resident_evaluation import ResidentEvaluator
    kinds=action_kinds()
    online_exit=None
    if config.get('online_exit'):
        from .online_exit import OnlineExit
        online_exit=OnlineExit(env,lambda obs:trainer.policy(*obs),root/'cache'/folder.name/'kernels',config['online_exit'])
    last_log=last_save=last_eval=offset;first=True
    try:
        status('evaluating')
        with recorder.operation('evaluation.prepare'):
            evaluator=ResidentEvaluator(folder,root,config,learner,next_evaluation_id(folder))
        evaluator.fault_recorder=recorder
        if evaluate(learner.params,evaluation_metadata(),'development' if resumed else 'initial'):
            save(folder/'best.pt',policy_checkpoint())
        last_eval=elapsed()
        status('critic_warmup' if warming else 'training')
        if warming and config.get('monte_carlo_warmup'):
            from .monte_carlo_warmup import fit
            report=fit(trainer,profile,config,root/'cache'/folder.name/'kernels',elapsed,
                       lambda row:append_json(folder/'metrics.jsonl',row))
            atomic_json(folder/'policy_unfreeze.json',dict(update=trainer.updates,steps=trainer.steps,
                        training_seconds=elapsed(),**report))
            warming=False;save_full();last_save=elapsed()
            torch.cuda.empty_cache()
        while budget.active(trainer.updates) if budget else time.time()<deadline:
            controls.sync(training_seconds=elapsed())
            deadline=controls.control.plan['parameters'].get('deadline',deadline)
            if budget and budget.exit_reason(trainer.updates,deadline,time.time())=='user_stop':
                interrupted=True
                break
            schedule=budget.scalars(profile,trainer.updates) if budget else None
            current_lr=schedule['lr'] if budget else learning_rate(profile,elapsed(),duration)
            if 'lr_final' in profile:learner.set_hyper(lr=current_lr)
            current_entropy=schedule['entropy'] if budget else entropy_coefficient(profile,elapsed(),duration)
            if 'entropy_final' in profile:learner.set_hyper(entropy=current_entropy)
            update_started=time.perf_counter()
            recorder.begin(trainer.updates,training_seconds=elapsed(),lr=current_lr,entropy=current_entropy,
                           training_stage='critic_warmup' if warming else 'ppo')
            if recorder.mode!='metadata':
                capture_started=time.perf_counter()
                with recorder.operation('boundary_snapshot'):
                    boundary=full_checkpoint(True)
                    boundary['fault_runtime']=dict(hyper=torch.utils.dlpack.from_dlpack(learner.hyper),
                        target_kl=torch.utils.dlpack.from_dlpack(learner.target_kl))
                    recorder.capture(boundary)
                recorder.timings['boundary_total_seconds']=time.perf_counter()-capture_started
            start=time.perf_counter()
            with recorder.operation('collect'):
                advantage,returns=trainer.collect();torch.cuda.synchronize();recorder.confirm('collect')
            with recorder.operation('rollout.capture'):recorder.record_rollout(trainer.actions)
            sampled=time.perf_counter()
            exit_metrics={}
            if online_exit is not None and not warming and (trainer.updates+1)%online_exit.interval==0:
                with recorder.operation('exit.search'):
                    exit_metrics.update(online_exit.search_and_store(trainer))
            before={}
            if warming:
                variance=returns.var(unbiased=False).clamp_min(1e-8)
                before=dict(preupdate_explained_variance=float(1-(returns-trainer.values).var(unbiased=False)/variance),
                            preupdate_normalized_value_error=float((returns-trainer.values).square().mean()/variance))
                warmup_episodes+=int(trainer.dones.sum())
            reference_coefficient=0.
            if learner.reference_enabled:
                reference_coefficient=(schedule['reference'] if budget else scheduled_reference(profile,elapsed())) if not warming else 0.
                learner.set_hyper(reference_kl_coef=reference_coefficient)
            recorder.learning(reference_kl_coef=reference_coefficient,value_only=warming,
                              lr=1e-3 if warming else current_lr,entropy=0. if warming else current_entropy)
            if first:
                # Torch and XLA have separate allocators. Release sampling/setup
                # scratch before XLA reserves its first optimizer workspace.
                torch.cuda.empty_cache()
                atomic_json(folder/'optimizer_memory_start.json',dict(
                    torch_allocated=torch.cuda.memory_allocated(),torch_reserved=torch.cuda.memory_reserved(),
                    cuda_free=torch.cuda.mem_get_info()[0],jax=learner.hyper.device.memory_stats()))
            with recorder.operation('learn'):
                loss=trainer.learn(advantage,returns,value_only=warming);torch.cuda.synchronize();recorder.confirm('learn')
            if online_exit is not None and not warming:
                with recorder.operation('exit.update'):
                    exit_metrics.update(online_exit.update(trainer,current_lr))
            finished=time.perf_counter()
            now=elapsed();count=config['batch']*config['rollout']
            if budget or first or now-last_log>=profile['log_seconds']:
                trainer.env.check_vocabulary()
                # Same definitions as the CPU learner: optimizer statistics are
                # minibatch means before each step; rollout statistics use the
                # values recorded while sampling.
                diagnostics={k:float(v) for k,v in jax.device_get(learner.last_statistics).items()}
                diagnostics.update(rollout_metrics(trainer,advantage,returns,kinds))
                row=dict(update=trainer.updates,steps=trainer.steps,seconds=now,training_seconds=now,
                    evaluation_active=False,schedule_update=trainer.updates-1 if budget else None,
                    schedule_progress=schedule['progress'] if budget else None,
                    loss=float(loss),learning_rate=1e-3 if warming else current_lr,entropy_coefficient=0. if warming else current_entropy,
                    fault_capture_mode=recorder.mode,fault_boundary_seconds=recorder.timings.get('boundary_total_seconds',0.),
                    samples_per_second_with_fault_capture=count/(finished-update_started),
                    training_stage='critic_warmup' if warming else 'ppo',policy_frozen=warming,
                    hierarchical_entropy=profile.get('hierarchical_entropy',True),
                    reference_kl_coefficient=reference_coefficient,
                    clip_epsilon=profile['clip'],value_coefficient=1. if warming else trainer.value_coef,
                    samples_per_second=count/(finished-start),sampling_samples_per_second=count/(sampled-start),
                    optimizer_samples_per_second=diagnostics['optimizer_samples']/(finished-sampled),
                    sampling_seconds=sampled-start,learning_seconds=finished-sampled,**before,**diagnostics,**exit_metrics)
                if env.scenario_reset is not None:
                    row['scenario_reset']=env.scenario_reset.report()
                    atomic_json(folder/'scenario_reset_status.json',row['scenario_reset'])
                append_json(folder/'metrics.jsonl',row);print(json.dumps(row),flush=True);last_log=now
            if (budget.due(trainer.updates,budget.checkpoint) if budget else first or now-last_save>=profile['checkpoint_seconds']):save_full();last_save=now
            if not warming and (budget.due(trainer.updates,budget.evaluation) if budget else now-last_eval>=profile['evaluation_seconds']):
                if evaluate(learner.params,evaluation_metadata()):save(folder/'best.pt',policy_checkpoint())
                last_eval=elapsed()
            if warming:
                ready=trainer.updates>=16 and warmup_episodes>=env.batch and before['preupdate_explained_variance']>=.5 and before['preupdate_normalized_value_error']<=.5
                warmup_streak=warmup_streak+1 if ready else 0
                if warmup_streak>=3:
                    baseline=load(folder/'initial.pt')['model']
                    unchanged=all(torch.equal(v.detach().cpu(),baseline[k]) for k,v in trainer.model.state_dict().items() if not k.startswith('critic.'))
                    if not unchanged:raise RuntimeError('Policy changed during value-only warmup')
                    atomic_json(folder/'policy_unfreeze.json',dict(update=trainer.updates,steps=trainer.steps,training_seconds=elapsed(),
                        policy_parameters_unchanged=unchanged,completed_episodes=warmup_episodes,**before))
                    if last_log!=now:
                        append_json(folder/'metrics.jsonl',dict(update=trainer.updates,steps=trainer.steps,
                            training_seconds=now,seconds=now,training_stage='critic_warmup',policy_frozen=True,
                            learning_rate=1e-3,entropy_coefficient=0.,value_coefficient=1.,**before))
                    learner.reset_optimizer();warming=False;save_full();last_save=elapsed()
            status('critic_warmup' if warming else 'training');first=False
        if budget and not interrupted and (trainer.updates!=budget.total or trainer.steps!=budget.total*config['batch']*config['rollout']):
            raise RuntimeError('Fixed-update task did not complete the exact sampling budget')
        stopped_at=time.perf_counter();training_seconds=elapsed();save_full()
        if writer:writer.flush()
        save(folder/'final.pt',policy_checkpoint())
        status('final_evaluation',completed_training_seconds=training_seconds)
        evaluate(learner.params,evaluation_metadata(),'final','last')
        evaluate(evaluator.best_params,evaluator.best_metadata,'final','best')
        results={name:json.loads((folder/'final_results'/(name+'.json')).read_text())['statistics'] for name in ('last','best')}
        atomic_json(folder/'summary.json',dict(training_seconds=training_seconds,steps=trainer.steps,updates=trainer.updates,
            user_requested_stop=interrupted if budget else None,budget_completed=not interrupted if budget else None,
            final_evaluations=results,best=json.loads((folder/'best.json').read_text())))
        status('paused' if interrupted else 'completed',completed_training_seconds=training_seconds,
               user_requested_stop=interrupted if budget else None,budget_completed=not interrupted if budget else None,final_evaluations=results)
    except BaseException as error:
        try:recorder.fail(error)
        except Exception as capture_error:print('CUDA evidence write failed: '+str(capture_error),flush=True)
        if recorder.operation_name.startswith('evaluation'):
            atomic_json(folder/'evaluation_status.json',dict(phase='failed',error=str(error),pid=os.getpid()))
        status('failed',error=str(error),failure_operation=recorder.operation_name);raise
    finally:
        recorder.close()
        if writer:writer.close()


def rollout_metrics(trainer,advantage,returns,kinds):
    """sc2shop.rl.monitoring.diagnostics over the whole rollout, on device."""
    import torch
    v,y,a=trainer.values.flatten().double(),returns.flatten().double(),advantage.flatten().double()
    variance=float(y.var(unbiased=False))
    # There are 65 actions. Avoid expanding the full rollout mask to int64
    # merely to count them (over 1 GiB at 32768 x 64 samples).
    legal=trainer.obs[3].flatten(0,1).sum(-1,dtype=torch.int16)
    fractions={}
    for kind,count in zip(kinds,torch.bincount(trainer.actions.flatten(),minlength=len(kinds)).tolist()):
        if count:fractions[kind]=fractions.get(kind,0)+count/a.numel()
    return dict(explained_variance=1-float((y-v).var(unbiased=False))/variance if variance>1e-12 else None,
        value_rmse=float((y-v).square().mean().sqrt()),value_mean=float(v.mean()),
        return_mean=float(y.mean()),return_std=float(y.std(unbiased=False)),
        advantage_mean=float(a.mean()),advantage_std=float(a.std(unbiased=False)),
        legal_actions_mean=float(legal.double().mean()),legal_actions_min=int(legal.min()),
        action_fraction=dict(sorted(fractions.items())),mean_reward=float(trainer.rewards.double().mean()))
