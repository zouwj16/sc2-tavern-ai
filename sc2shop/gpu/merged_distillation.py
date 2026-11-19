"""GPU-only specialist routing, four-teacher calibration and online distillation."""
from sc2shop.rounds import final_round_value
import hashlib
import json
import os
from pathlib import Path
import time


def select_teachers(values, scales, rounds, heroes, locked, specialists):
    import torch
    locked = torch.where(rounds < 8, -1, locked)
    selected = (values*scales).argmax(1)
    locked = torch.where((rounds >= 8) & (locked < 0), selected, locked)
    selected = torch.where(locked >= 0, locked, selected)
    for hero, index in specialists.items():
        selected = torch.where(heroes == hero, index, selected)
    return selected, locked


class Router:
    def __init__(self, device, teachers, scales):
        import torch
        import jax
        from .distillation import student, DistillationLearner
        from sc2shop.native.heroes import NAMES
        self.torch, self.jax = torch, jax
        self.teachers = teachers
        self.models = []
        self.schema_extensions = []
        for entry in teachers:
            saved = torch.load(entry['checkpoint'], map_location='cpu', weights_only=False)
            from .hero_scope import prepare_hero_slots,validate_model_scope
            saved,expanded=prepare_hero_slots(saved)
            validate_model_scope(saved['model'],{})
            self.schema_extensions.append(dict(checkpoint=entry['checkpoint'],hero_slots=expanded))
            model = student(device, saved['architecture'])
            model.load_state_dict(saved['model'], strict=True)
            learner = DistillationLearner(model)
            self.models.append((learner, saved['architecture']))
        self.value_scales = torch.tensor([*scales, *(t.get('value_scale',1.) for t in teachers[len(scales):])], device='cuda')
        self.scales = self.value_scales[:len(scales)]
        self.specialists = {NAMES.index(t['hero'])+1:i for i,t in enumerate(teachers) if t.get('hero')}
        self.reset(device.batch)

    def reset(self, batch):
        self.locked = self.torch.full((batch,), -1, device='cuda', dtype=self.torch.long)

    def __call__(self, obs):
        torch, jax = self.torch, self.jax
        outputs = []
        for learner, architecture in self.models:
            inputs = list(obs)
            if not architecture['observation_encoding'].startswith('rich-countdense-menu-roles'):
                inputs[1] = inputs[1][:,:31].contiguous()
            output = learner.predict(learner.params, *(jax.dlpack.from_dlpack(x) for x in inputs))
            outputs.append(tuple(torch.utils.dlpack.from_dlpack(x) for x in output))
        rounds = torch.expm1(obs[0][:,0].float()*5).round().long()
        heroes = torch.expm1(obs[0][:,1].float()*5).round().long()
        values = torch.stack([x[1] for x in outputs[:4]], 1)
        selected, self.locked = select_teachers(values,self.scales,rounds,heroes,self.locked,self.specialists)
        self.selected = selected
        rows = torch.arange(len(selected),device='cuda')
        return (torch.stack([x[0] for x in outputs],1)[rows,selected],
                torch.stack([x[1] for x in outputs],1)[rows,selected]*self.value_scales[selected])


def run(runtime, config):
    os.environ['CUDA_VISIBLE_DEVICES'] = config['learner_gpu']
    os.sched_setaffinity(0, set(config['learner_cpus']))
    import numpy as np
    import torch
    import jax
    from sc2shop import runs
    from sc2shop.rl.monitoring import atomic_json, append_json
    from sc2shop.rl.evaluation_metrics import evaluation_result
    from sc2shop.rl.evaluation_publication import publish_evaluation
    from sc2shop.distillation.environment import load_formal_environment
    from sc2shop.native.heroes import SUPPORTED_NAMES as NAMES
    from .hero_scope import balanced_heroes
    from sc2shop.native.rules import default_packs
    from .runtime import DeviceStorage
    from .evaluation import FullEvaluator, device_options
    from .distillation import student, DistillationLearner
    from .distillation_cycle import DistillationCycle
    torch.set_num_threads(2)
    torch.manual_seed(config['seed'])
    root = Path(config['root']); folder = root/config['storage_root']/config['run_name']
    runs.register(folder, 'distill', display={'detail':config.get('display_detail','专项 + 四族老师 · GPU蒸馏')})
    (folder/'logs').mkdir(exist_ok=True)
    profile = load_formal_environment(runtime,config['environment'])
    continuation=config.get('continuation')
    saved = torch.load(continuation or config['student'],map_location='cpu',weights_only=False)
    from .hero_scope import prepare_hero_slots,validate_model_scope
    expansion=None
    if not continuation:
        saved,expanded=prepare_hero_slots(saved)
        expansion=dict(hero_slots=expanded)
    validate_model_scope(saved['model'],{})
    profile.update(gpu_observation_encoding=saved['architecture']['observation_encoding'], hero='', hero_pool=NAMES)
    build = root/'cache'/config['run_name']
    env = DeviceStorage(config['batch'],build,training=True,**device_options(profile))
    architecture = saved['architecture']
    model = student(env,architecture); model.load_state_dict(saved['model'],strict=True)
    router = Router(env,config['teachers'],config['router_scales'])
    atomic_json(folder/'hero-schema-extensions.json',dict(student=expansion,teachers=router.schema_extensions))
    rng = np.random.default_rng(config['seed'])
    resume_stage=config.get('resume_stage',False)
    updates=saved.get('update',0) if resume_stage else 0
    steps=saved.get('steps',0) if resume_stage else 0
    cycles=saved.get('cycle',0) if resume_stage else 0
    started=None; live_deadline=None
    previous_seconds=saved.get('training_seconds',0) if resume_stage else 0
    def status(phase, **extra):
        atomic_json(folder/'status.json',dict(phase=phase,heartbeat=time.time(),update=updates,steps=steps,
            training_seconds=previous_seconds+(0 if started is None else time.monotonic()-started),
            **({'deadline':live_deadline.deadline} if live_deadline else {}),
            training_kind='supervised-distillation',parameters=architecture['parameters'],**extra))
    atomic_json(folder/'config.json',dict(profile,architecture=architecture,backend='cuda-jax',training_kind='supervised-distillation'))
    atomic_json(folder/'gpu_config.json',dict(config,environment=profile,architecture=architecture))
    atomic_json(folder/'launch.json',dict(runtime=str(runtime),initialization=config['student'],teachers=config['teachers']))
    def cases(heroes, seed):
        seeds=np.arange(len(heroes),dtype=np.int64)+seed
        packs=np.array([sum(1<<p for p in default_packs(int(s))) for s in seeds],np.int32)
        return seeds,np.array(heroes,np.int32),packs
    def reset(device, starts):
        device.reset(*(torch.as_tensor(x,device='cuda',dtype=t) for x,t in zip(starts,(torch.int64,torch.int32,torch.int32))))

    from .router_calibration import load_calibration
    measured_router = (load_calibration(config,folder,saved if continuation else None)
                       if len(config['teachers'])>=4 else None)
    if len(config['teachers'])==1:
        if config['teachers'][0].get('hero') or len(config['router_scales'])!=1:
            raise ValueError('Single-teacher distillation requires one general teacher and one scale')
        atomic_json(folder/'router.json',dict(mode='single-teacher',teacher=config['teachers'][0]['name'],
            scales=router.scales.cpu().tolist(),confirmation_shares=[1.],lock_round=8))
    elif measured_router is not None:
        router.scales.copy_(torch.tensor(measured_router['scales'],device='cuda'))
        atomic_json(folder/'router.json',measured_router)
    else:
        from .router_calibration import calibrate,calibration_heroes
        count=len(calibration_heroes())
        calibration=DeviceStorage(count*config.get('calibration_per_hero',32),build,**device_options(profile))
        confirmation=DeviceStorage(count*config.get('confirmation_per_hero',64),build,**device_options(profile))
        def record_calibration(report):
            status('calibrating',iteration=len(report.get('history',[])))
            atomic_json(folder/'router-calibration.json',report)
            print(json.dumps(dict(phase=report['phase'],history=report.get('history',[])[-1:])),flush=True)
        measured=calibrate(router,FullEvaluator(calibration,build,profile),FullEvaluator(confirmation,build,profile),
            seed=config['seed']+100000,target=config['router_target'],iterations=config.get('calibration_iterations',48),
            tolerance=config.get('calibration_tolerance',.015),confirmation_tolerance=config.get('confirmation_tolerance',.02),
            neutral_share_range=config.get('neutral_share_range'),record=record_calibration)
        atomic_json(folder/'router.json',measured)
        del calibration,confirmation
    router.reset(env.batch)
    reset(env,cases(balanced_heroes(profile,env.batch),config['seed']))
    # One fresh batch estimates the value target scale; no parameter fitting here.
    if continuation:value_std=saved['value_std']
    else:
        # Teacher values grow by an order of magnitude over an episode, so the
        # opening batch alone (std ~1.2 against ~4 over training rows) inflated the
        # value term about tenfold and slowed policy learning. Measure the scale
        # over teacher-played episodes on a side batch; the global RNG and the
        # training worlds are untouched.
        scale_env=DeviceStorage(config.get('value_scale_batch',1024),build,training=True,**device_options(profile))
        reset(scale_env,cases(balanced_heroes(profile,scale_env.batch),config['seed']+1))
        router.reset(scale_env.batch)
        generator=torch.Generator(device='cuda');generator.manual_seed(config['seed'])
        values=[]
        for _ in range(config.get('value_scale_steps',512)):
            logits,v=router(scale_env.observe());values.append(v.float())
            actions=torch.multinomial(logits.float().softmax(-1),1,generator=generator).squeeze(-1)
            scale_env.advance(actions,scale_env.rewards,scale_env.dones)
        value_std=max(float(torch.cat(values).std()),1.)
        atomic_json(folder/'value-scale.json',dict(value_std=value_std,batch=scale_env.batch,steps=len(values),
            opening_std=float(values[0].std())))
        del scale_env,values
        router.reset(env.batch)
    value_weight=config.get('value_weight',.5)
    learner=DistillationLearner(model,lr=config['learning_rate'],hard_weight=config.get('hard_weight',.25),
                               value_weight=value_weight,value_std=value_std,
                               error_weight=config.get('error_weight',1.),error_margin=config.get('error_margin',.1),
                               specialist_hard_weight=config.get('specialist_hard_weight'),
                               specialist_hero_ids=tuple(router.specialists))
    if continuation:
        learner.restore(saved['jax_learner'])
        old_count=len(saved['worlds'])
        if old_count>env.batch:raise ValueError('Continuation cannot discard unfinished worlds')
        env.state[:old_count].copy_(saved['worlds'])
        router.locked[:old_count].copy_(saved['router_locked'])
        rng.bit_generator.state=saved['numpy_rng']
        torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state(saved['cuda_rng'])
        verified=all(torch.equal(torch.utils.dlpack.from_dlpack(getattr(learner,key)[name]).cpu(),value)
            for key in ('params','m','v') for name,value in saved['jax_learner'][key].items())
        verified=verified and torch.equal(env.state[:old_count].cpu(),saved['worlds'])
        verified=verified and int(learner.step)==int(saved['jax_learner']['step'])
        verified=verified and torch.equal(router.locked[:old_count].cpu(),saved['router_locked'])
        verified=verified and torch.equal(torch.get_rng_state(),saved['torch_rng'])
        verified=verified and torch.equal(torch.cuda.get_rng_state(),saved['cuda_rng'])
        verified=verified and rng.bit_generator.state==saved['numpy_rng']
        if not verified:raise ValueError('Continuation state differs from saved checkpoint')
        atomic_json(folder/'continuation-verification.json',dict(passed=True,source=str(continuation),
            source_update=saved['update'],source_steps=saved['steps'],preserved_worlds=old_count,
            new_worlds=env.batch-old_count,value_std=value_std,
            optimizer_step=int(learner.step),stage_counters='new stage, retained optimizer state',
            replay='fresh device reservoirs; old checkpoint did not contain replay'))
    if config.get('router_backend')=='sparse':
        from .distillation_router import SparseRouter
        router=SparseRouter(router,config.get('router_chunk',512))
    initial=jax.tree.map(lambda x:x.copy(),learner.params)
    cycle=DistillationCycle(env,router,learner,config['rollout'],config['minibatch'],config.get('replay_capacity',524288),
        balanced=config.get('balanced_decisions',False),recent_fraction=config.get('recent_correction_fraction',0.),
        replay_mode=config.get('replay_mode','reservoir'),
        replay_decisions_only=config.get('replay_decisions_only',False),
        history_root=folder/('history-'+str(time.time_ns())),
        history_max_bytes=config.get('history_max_bytes',0),
        history_cache_bytes=config.get('history_cache_bytes',128*2**30),
        collection_rollouts=config.get('collection_rollouts',1),learning_passes=config.get('learning_passes',1))
    history_restored=False
    if resume_stage and config.get('reset_replay'):
        if saved.get('replay_history') is not None:
            cycle.replay.rng.bit_generator.state=saved['replay_history']['rng']
        atomic_json(folder/'history-reset.json',dict(requested=True,source_update=saved['update'],
            restored_rows=0,preserved_replay_rng=saved.get('replay_history') is not None))
    elif resume_stage and saved.get('replay_history') is not None:
        if not hasattr(cycle.replay,'restore'):raise ValueError('History checkpoint requires full-history replay')
        cycle.replay.restore(saved['replay_history'],env.state.device)
        history_restored=True
        atomic_json(folder/'history-restore.json',dict(passed=True,rows_seen=cycle.replay.rows_seen,
            teacher_rows=len(cycle.replay.teacher),correction_rows=len(cycle.replay.correction)))
    from .distillation_sampling_control import SamplingControl
    sampling_control=SamplingControl(folder,cycle.replay,
        {hero:config['teachers'][index]['hero'] for hero,index in router.specialists.items()},
        saved.get('sampling_control') if resume_stage else config.get('sampling_control'))
    status('compiling')
    compile_seconds=cycle.compile()
    atomic_json(folder/'compilation.json',dict(seconds=compile_seconds,optimizer_updates=0,budget_started=False))
    started=time.monotonic(); best=-float('inf')
    def predict(obs, params=None):
        return tuple(torch.utils.dlpack.from_dlpack(x) for x in learner.predict(
            learner.params if params is None else params,*(jax.dlpack.from_dlpack(x) for x in obs)))
    def checkpoint(name):
        checkpoint=dict(model={k:torch.utils.dlpack.from_dlpack(v).cpu() for k,v in learner.params.items()},
            architecture=architecture,update=updates,steps=steps,training_seconds=previous_seconds+time.monotonic()-started,
            jax_learner=jax.tree.map(lambda x:torch.utils.dlpack.from_dlpack(x).cpu(),
                dict(params=learner.params,m=learner.m,v=learner.v,step=learner.step)),
            worlds=env.state.cpu(),router_locked=router.locked.cpu(),router_scales=router.scales.cpu(),
            numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),
            teachers=config['teachers'],replay_resume='fresh device reservoirs',value_distilled=bool(value_weight),value_std=value_std,
            value_target_protocol='teacher-scaled-v1',
            source_update=saved.get('update',0) if continuation else 0,cycle=cycles,best_objective=best,
            sampling_control=sampling_control.plan)
        if hasattr(cycle.replay,'snapshot'):
            checkpoint['replay_history']=cycle.replay.snapshot()
            checkpoint['replay_resume']='lossless file prefixes with checksums and replay RNG'
        path=folder/name;torch.save(checkpoint,path.with_suffix('.tmp'));path.with_suffix('.tmp').replace(path)
    if not resume_stage:checkpoint('initial.pt')
    teacher_folder=folder.parent/config['teacher_run_name']
    runs.register(teacher_folder,'eval',display={'detail':config.get('teacher_display_detail','蒸馏老师基线 · 专项 + 四族老师')})
    atomic_json(teacher_folder/'config.json',dict(profile,backend='cuda-jax',training_kind='teacher-evaluation'))
    atomic_json(teacher_folder/'launch.json',dict(runtime=str(runtime),teachers=config['teachers'],router=str(folder/'router.json')))
    from .distillation_baseline import pin as pin_teacher, comparison
    teacher_reference=pin_teacher(folder,teacher_folder,config['teachers'],router.scales.cpu().tolist(),NAMES) if resume_stage else None
    def evaluate(stage, params=None):
        nonlocal best,teacher_reference
        status('evaluating',stage=stage)
        count=config['evaluation_episodes']
        roles=('teacher','student') if teacher_reference is None else ('student',)
        lock=router.locked
        results={}
        for who in roles:
            role_count=len(NAMES)*64 if who=='teacher' else count
            d=DeviceStorage(role_count,build,**device_options(profile));full=FullEvaluator(d,build,profile)
            starts=cases(balanced_heroes(profile,role_count),int(rng.integers(10**8,10**9)))
            if who=='teacher':router.reset(role_count)
            policy=router if who=='teacher' else lambda obs:predict(obs,params)
            baseline=config.get('teacher_baseline') if stage=='initial' and who=='teacher' else None
            if baseline:
                payload=Path(baseline).read_bytes()
                if hashlib.sha256(payload).hexdigest()!=config['teacher_baseline_sha256']:raise ValueError('Teacher baseline changed')
                result=json.loads(payload);episodes=result['episodes'];timing={'reused_verified_baseline':True}
                if len(episodes)!=role_count or result['policy']!='argmax':raise ValueError('Teacher baseline budget or policy differs')
            else:
                episodes,timing=full.run_device(starts,policy)
                result=evaluation_result(episodes,strict=True,suite='full',suite_id=hashlib.sha256(starts[0].tobytes()).hexdigest(),
                    update=0 if params is not None else updates,steps=0 if params is not None else steps,
                    policy='argmax',card_pool='formal',completed_at=time.time(),evaluation_backend='cuda')
            if stage!='final':publish_evaluation(teacher_folder if who=='teacher' else folder,result)
            results[who]=dict(objective=float(np.mean([e['objective'] for e in episodes])),
                final_power=float(np.mean([final_round_value(e['rounds']) for e in episodes])),timing=timing)
            if who=='teacher':teacher_reference=pin_teacher(folder,teacher_folder,config['teachers'],router.scales.cpu().tolist(),NAMES)
        router.locked=lock
        measured=comparison(results['student'],teacher_reference,count)
        ratios=measured['ratios']
        atomic_json(folder/(stage+'-'+str(updates)+'.json'),measured)
        if stage!='final' and results['student']['objective']>best:
            best=results['student']['objective'];checkpoint('best.pt')
        return ratios
    # The frozen teacher mixture and the untouched student are visible baselines
    # before any supervised update. Calibration is not a strength evaluation.
    if not resume_stage:evaluate('initial',initial)
    else:
        previous=json.loads((folder/'initial-0.json').read_text())
        best=previous['results']['student']['objective']
        # Keep the existing best checkpoint threshold across a same-run resume.
        best=max(best,saved.get('best_objective',-float('inf')))
        for record in folder.glob('development-*.json'):
            best=max(best,json.loads(record.read_text())['results']['student']['objective'])
    atomic_json(teacher_folder/'status.json',dict(phase='completed',heartbeat=time.time(),update=0))
    import urllib.request, urllib.parse
    def baseline_visible(path):
        with urllib.request.urlopen('http://127.0.0.1:18767/api/runs',timeout=10) as response:
            matches=[r for r in json.load(response) if path.name in r.get('members',[r['name']])]
        if len(matches)!=1:raise ValueError('Baseline is not uniquely visible: '+path.name)
        url='http://127.0.0.1:18767/api/chart-data?'+urllib.parse.urlencode(dict(names=matches[0]['name']))
        with urllib.request.urlopen(url,timeout=10) as response:chart=json.load(response)
        rows=[r for r in chart['trajectories'] if path.name in r.get('members',[r['name']])]
        if len(rows)!=1 or not rows[0]['evaluations']['count']:
            raise ValueError('Baseline curve not visible: '+path.name)
        return dict(run=path.name,evaluation_points=rows[0]['evaluations']['count'])
    # Optional: hold the student until a live dashboard (sc2shop-dashboard on port 18767) shows both baselines.
    if not config.get('wait_for_dashboard'):
        if not resume_stage:
            atomic_json(folder/'baseline_publication.json',dict(passed=None,state='skipped',checked_at=time.time()))
    while config.get('wait_for_dashboard'):
        try:
            visible=[baseline_visible(p) for p in (teacher_folder,folder)]
            if not resume_stage:
                atomic_json(folder/'baseline_publication.json',dict(passed=True,checked_at=time.time(),runs=visible,student_updates=0))
            break
        except Exception as error:
            status('waiting_for_baseline_dashboard',error=str(error));time.sleep(10)
    initial=None;started=time.monotonic()
    if resume_stage and 'resume_total_training_seconds' in config:
        from .training_budget import activate
        config=dict(config,resume_deadline=activate(folder,config,previous_seconds))
    from .distillation_control import Deadline
    live_deadline=Deadline(folder,config['hours'],deadline=config.get('resume_deadline'))
    checkpoint('latest.pt')
    last_eval=last_save=started
    from .distillation_initial_metrics import initial_metrics
    def publish_initial_metrics():
        path=folder/'initial-metrics.json'
        if not resume_stage and not path.exists() and getattr(cycle,'fixed_initial',None):
            atomic_json(path,initial_metrics(cycle.fixed_initial,config))
    try:
        warmup=[]
        for i in range(0 if history_restored else config.get('replay_warmup_cycles',0)):
            status('collecting',stage='replay-warmup')
            warmup.append(cycle.step(i%2==0,collect_only=True))
            publish_initial_metrics()
        if warmup:atomic_json(folder/'replay-warmup.json',dict(cycles=len(warmup),rows=env.batch*config['rollout']*len(warmup),records=warmup,fixed_initial=cycle.fixed_initial))
        max_cycles=config.get('max_cycles')
        from .schedules import distillation_learning_rate
        while live_deadline.active() and (max_cycles is None or cycles<max_cycles):
            sampling_control.sync(updates)
            status('collecting')
            lr=distillation_learning_rate(config,cycles,previous_seconds+time.monotonic()-started)
            if live_deadline.learning_rate is not None:lr=live_deadline.learning_rate
            learner.set_hyper(lr=lr)
            measured=cycle.step(cycles%2==0)
            publish_initial_metrics()
            env.check_vocabulary()
            updates+=measured['optimizer_updates'];steps+=measured['collected_rows'];cycles+=1
            row=dict(update=updates,steps=steps,training_seconds=previous_seconds+time.monotonic()-started,seconds=previous_seconds+time.monotonic()-started,
                loss=measured['supervised_loss'],learning_rate=lr,value_weight=value_weight,training_kind='supervised-distillation',
                distillation_loss_protocol='kl-hard-ce-value-v1',sampling_control_revision=sampling_control.plan['revision'],**measured)
            append_json(folder/'metrics.jsonl',row);print(json.dumps(row),flush=True);status('training',loss=measured['supervised_loss'])
            if time.monotonic()-last_save>=120 or cycles==1:checkpoint('latest.pt');last_save=time.monotonic()
            evaluate_now=time.monotonic()-last_eval>=config.get('evaluation_seconds',300)
            if evaluate_now:
                last_eval=time.monotonic()
                evaluate('development')
        checkpoint('latest.pt')
        if not (folder/f'development-{updates}.json').exists():evaluate('development')
        ratios=evaluate('final');checkpoint('final.pt')
        status('completed',ratios=ratios,completed_cycles=cycles,requested_cycles=max_cycles,
               fixed_budget_completed=max_cycles is None or cycles==max_cycles)
    except BaseException as error:
        status('failed',error=str(error));raise
