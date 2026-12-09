"""Frozen-runtime preparation and execution for CUDA environment / JAX jobs.

Each job copies committed source into ``releases/<name>``, writes its launch
configuration there and seals the file inventory in ``RUNTIME.json``. The job
process re-checks the seal before running, so a prepared runtime is never edited.
"""
import hashlib
import json
import os
from pathlib import Path


def read(path): return json.loads(Path(path).read_text('utf8'))
def sha(path):
    # Scenario banks can be much larger than policy checkpoints. Hashing a
    # sealed runtime must not allocate another whole bank in host memory.
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def write(path, value):
    path = Path(path); temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), 'utf8'); os.replace(temporary, path)


def inventory(runtime):
    return {p.relative_to(runtime).as_posix(): sha(p) for p in sorted(Path(runtime).rglob('*'))
            if p.is_file() and p.name != 'RUNTIME.json' and '__pycache__' not in p.parts and p.suffix != '.pyc'}


def seal(runtime, kind):
    write(Path(runtime)/'RUNTIME.json', dict(kind=kind, files=inventory(runtime)))


def check_seal(runtime):
    runtime = Path(runtime)
    if inventory(runtime) != read(runtime/'RUNTIME.json')['files']:
        raise ValueError('Runtime changed after preparation: '+str(runtime))
    return read(runtime/'RUNTIME.json')['kind']


def bind_scenario_bank(config, runtime):
    """Use the new sealed copy on prepare/resume, not an old runtime's path."""
    spec=config.get('scenario_reset')
    if spec:
        bank=Path(runtime)/'scenario-bank.pt'
        if sha(bank)!=spec['sha256']:raise ValueError('Copied scenario bank checksum differs')
        spec['bank']=str(bank)


def jax_environment(root, runtime, config=None, base=None):
    """Process environment for JAX jobs; an optional isolated dependency directory is used when present.

    ``SC2_JAX_DEPS`` (default ``<root>/envs/gpu-jax``) may hold a separately installed JAX/cuDNN tree.
    """
    root = Path(root); config = config or {}
    from .settings import apply_environment
    environment = apply_environment(root, base)
    deps = Path(config.get('jax_deps') or environment.get('SC2_JAX_DEPS') or root/'envs/gpu-jax')
    from .compilation_cache import repair_metadata
    repair_metadata(root/'cache/jax-compilation')
    environment.update(PYTHONPATH=str(runtime)+(':'+str(deps) if deps.is_dir() else ''),
        JAX_COMPILATION_CACHE_DIR=str(root/'cache/jax-compilation'),
        JAX_COMPILATION_CACHE_MAX_SIZE=str(4*1024**3),
        SC2_GPU_KERNEL_CACHE=str(root/'cache/cuda-kernels'),
        XLA_PYTHON_CLIENT_PREALLOCATE='false',
        XLA_PYTHON_CLIENT_ALLOCATOR=config.get('jax_allocator','platform'))
    cudnn = deps/'nvidia/cudnn/lib'
    if (cudnn/'libcudnn.so.9').is_file():
        environment.update(LD_LIBRARY_PATH=str(cudnn)+':/usr/local/cuda/lib64:'+environment.get('LD_LIBRARY_PATH',''),
                           LD_PRELOAD=str(cudnn/'libcudnn.so.9'))
    if config.get('xla_flags'): environment['XLA_FLAGS'] = config['xla_flags']
    if config.get('fault_capture')=='sync':environment['SC2_GPU_LINEINFO']='1'
    environment.pop('CUDA_VISIBLE_DEVICES', None)
    return environment


def training_profile(profile):
    """Environment configuration of a PPO profile with its initial live rules applied."""
    from sc2shop.native.rules import load_rules
    from sc2shop.native.live_rules import effective, normalize
    rules = load_rules()
    plan = normalize(profile['initial_live_rules'], rules)
    live, _ = effective(plan, 0, rules, 0.)
    from sc2shop.native.heroes import supported_names
    config = dict(profile['config'], live_rules_effective=live)
    if plan['temporary']:
        config['initial_live_rules'] = plan
    names = supported_names(config)
    config['hero_pool'] = [] if config.get('hero') else list(names)
    return config


def prepare_train(runtime, request, plan):
    """New PPO run from weights or an explicit full-state stage continuation."""
    import torch
    runtime = Path(runtime)
    profile = read(runtime/request['profile'])
    if profile['gpu'].get('evaluation_gpu') is not None:
        raise ValueError('External evaluation GPUs are retired; use resident evaluation on the learner GPU')
    from sc2shop.rl.reference_policy import validate_source, validate as validate_reference
    validate_reference(profile['config'])
    weights = Path(request['initialization'])
    if not weights.is_absolute(): weights = Path(request['root'])/weights
    checkpoint = torch.load(weights, map_location='cpu', weights_only=False)
    validate_source(profile['config'], checkpoint)
    kind = checkpoint.get('architecture', {}).get('kind', '')
    if kind != 'gpu-compact-mlp' and not kind.startswith('gpu-entity'):
        raise ValueError('CUDA PPO requires a GPU student checkpoint, got '+(kind or 'a legacy Torch checkpoint'))
    source_origin = checkpoint.get('origin') or {}
    origin = dict(path=str(weights), sha256=sha(weights),
                  update=checkpoint.get('update', checkpoint.get('updates', source_origin.get('update'))),
                  steps=checkpoint.get('steps', source_origin.get('steps')))
    stage = request.get('continuation', False)
    for key in ('lr', 'lr_final'):
        if request.get(key) is not None:
            value = float(request[key])
            if not (0 < value < 1):
                raise ValueError(f'--{key.replace("_", "-")} must be in (0, 1)')
            profile['config'][key] = value
    if request.get('lr') is not None and request.get('lr_final') is None:
        profile['config']['lr_final'] = profile['config']['lr']
    if request.get('balanced_reward'):
        if request.get('race_guidance_hours') is not None:
            raise ValueError('--race-guidance-hours cannot be combined with --balanced-reward')
        profile['initial_live_rules']['permanent']['card_race_multipliers']=dict(zip(
            ('terran','protoss','zerg','neutral'),checkpoint['router_scales'].tolist()))
        profile['config']['reference_kl_decay_seconds']=0.
        profile['gpu']['value_warmup']=True
    if request.get('race_guidance_hours') is not None:
        if stage:
            raise ValueError('--race-guidance-hours cannot be combined with --continuation')
        guidance_hours = float(request['race_guidance_hours'])
        guidance_mult = float(request.get('race_guidance_multiplier', 0.5))
        if not (0 < guidance_hours <= request['hours']):
            raise ValueError('--race-guidance-hours must be in (0, hours]')
        if not (0. <= guidance_mult <= 10.):
            raise ValueError('--race-guidance-multiplier must be in [0, 10]')
        target_race = {'T': 'terran', 'Z': 'zerg', 'P': 'protoss', 'N': 'neutral'}[request['lane']]
        others = {race: guidance_mult for race in ('terran', 'zerg', 'protoss', 'neutral') if race != target_race}
        profile['initial_live_rules'].setdefault('temporary', []).append(dict(
            id='race-guidance', start_seconds=0.0, end_seconds=guidance_hours * 3600.0,
            fade_seconds=0.0, card_race_multipliers=others))
    if request.get('distributional_value'):
        if stage:
            raise ValueError('--distributional-value requires weights-only --initialization, not --continuation')
        profile['gpu']['value_warmup']=True
        profile['gpu']['monte_carlo_warmup']=True
    if request.get('online_exit'):
        spec = dict(batch=512, parallel=4, simulations=32, depth=4, chance=2, topk=5,
                    prior_floor=0.01, exploration=0.5, transition_block=1, confidence=0.90,
                    beta=4.0, visit_shrinkage=4.0, advantage_clip=2.0, interval=1,
                    updates=4, minibatch=2048, min_buffer=4096, lr_scale=0.25, target_kl=0.02,
                    capacity=32768)
        if request.get('exit_interval') is not None:
            spec['interval'] = int(request['exit_interval'])
        if request.get('exit_lr_scale') is not None:
            spec['lr_scale'] = float(request['exit_lr_scale'])
        if request.get('exit_beta') is not None:
            spec['beta'] = float(request['exit_beta'])
        if spec['interval'] < 1 or not (0 < spec['lr_scale'] <= 2.0) or not (0 < spec['beta'] <= 20.0):
            raise ValueError('Invalid online ExIt hyperparameters')
        profile['gpu']['online_exit'] = spec
    environment = training_profile(profile)
    from sc2shop.rl.evaluation_sampling import default_budget
    episodes = default_budget(environment)
    environment.update(eval_episodes=episodes, eval_full_episodes=episodes)
    if stage:
        environment.update(entropy=.01, entropy_final=.01)
    from sc2shop.gpu.hero_scope import prepare_hero_slots, validate_model_scope
    if not stage:
        checkpoint, expansion = prepare_hero_slots(checkpoint)
        if expansion:write(runtime/'HERO_EXTENSION.json',dict(expansion,source=origin))
        if request.get('distributional_value'):
            from sc2shop.gpu.student_expansion import expand
            router_scales = checkpoint.get('router_scales')
            checkpoint, dist_receipt = expand(checkpoint, distributional_value=True)
            if router_scales is not None:
                checkpoint['router_scales'] = router_scales
            write(runtime/'DISTRIBUTIONAL_VALUE_EXPANSION.json', dict(dist_receipt, source=origin))
    validate_model_scope(checkpoint['model'],environment)
    if stage:
        required = {'model','architecture','optimizer','jax_learner','worlds','updates','steps','torch_rng','cuda_rng','applied_profile','training_seconds'}
        if required-set(checkpoint): raise ValueError('Continuation needs a full CUDA PPO state: '+str(sorted(required-set(checkpoint))))
        if checkpoint['worlds'].shape[0] != profile['gpu']['batch']:
            raise ValueError('Continuation must preserve the saved world batch size')
        import shutil
        shutil.copy2(weights, runtime/'initialization.pt')
    else:
        torch.save(dict(model=checkpoint['model'], architecture=checkpoint['architecture'], origin=origin), runtime/'initialization.pt')
    environment['gpu_observation_encoding'] = checkpoint['architecture'].get('observation_encoding', 'descriptors')
    if 'policy_descriptors' in checkpoint['architecture']:
        environment['policy_descriptors'] = checkpoint['architecture']['policy_descriptors']
    write(runtime/'train_config.json', dict(environment, backend='cuda-jax-ppo', training_kind='ppo'))
    config = dict(profile['gpu'], root=request['root'], storage_root=request['storage_root'], run_name=request['name'],
        hours=request['hours'], learner_gpu=plan['gpus'][0]['uuid'], learner_cpus=plan['learner_cpus'],
        environment=environment, origin=origin, width=checkpoint['architecture']['width'],
        architecture=checkpoint['architecture'])
    if request.get('jax_deps'): config['jax_deps'] = request['jax_deps']
    config['evaluation_episodes'] = episodes
    if config.get('scenario_reset'):
        import shutil
        spec=dict(config['scenario_reset']);bank=Path(spec['bank'])
        if not bank.is_absolute():bank=Path(request['root'])/bank
        if sha(bank)!=spec['sha256']:raise ValueError('Scenario bank checksum changed before launch')
        if not 0 < spec['probability'] <= .2:raise ValueError('Scenario resets cannot exceed 20%')
        shutil.copy2(bank,runtime/'scenario-bank.pt')
        config['scenario_reset']=spec;bind_scenario_bank(config,runtime)
    if stage:
        config.update(stage_continuation=True, initial_steps=checkpoint['steps'], initial_update=checkpoint['update'],
                      source_training_seconds=checkpoint['training_seconds'])
    path = runtime/'configs/training/launch-gpu-rl.json'; write(path, config)
    write(runtime/'PREFLIGHT.json', dict(passed=True, source_weights=origin, backend='cuda-jax-ppo',
        parameters=sum(v.numel() for v in checkpoint['model'].values()), initialization='full-PPO-new-stage' if stage else 'weights-only-new-PPO-Adam'))
    seal(runtime, 'cuda-jax-ppo')
    return path


def prepare_distill(runtime, request, plan):
    """Online distillation from routed, checksummed frozen teachers into one student."""
    from sc2shop.distillation.environment import load_environment
    runtime = Path(runtime)
    config = read(runtime/request['distill_config'])
    from .settings import merge
    config = merge(config, request.get('distillation', {}))
    if request.get('rl_models'):
        from .rl_models import configure
        config = configure(config, runtime, request)
    elif request.get('base_only'):
        config['teachers']=[t for t in config['teachers'] if not t.get('hero')]
        config['display_detail']='自然 FIFO · 四族老师'
        config['teacher_display_detail']='蒸馏老师基线 · 四族老师'
    if config.get('required_specialists') and not request.get('base_only'):
        from .rl_models import SPECIALISTS
        missing = set(SPECIALISTS.values())-{t.get('hero') for t in config['teachers']}
        if missing: raise ValueError('Missing registered specialists: '+', '.join(sorted(missing)))
    if config.get('evaluation_gpu') is not None:
        raise ValueError('External evaluation GPUs are retired; use the resident learner GPU')
    if config.get('backend') != 'cuda-jax-distillation':
        raise ValueError('Distillation configs must set backend=cuda-jax-distillation')
    teachers = config['teachers']
    if not any(teacher.get('hero') for teacher in teachers):
        config.pop('sampling_control', None)
        config.pop('specialist_hard_weight', None)
    if not request.get('rl_models'):
        # Relative checkpoint paths are inside --root; a missing checksum is pinned at launch.
        def pinned(path, expected, label):
            path = Path(path) if Path(path).is_absolute() else Path(request['root'])/path
            actual = sha(path)
            if expected and actual != expected:
                raise ValueError('Registered %s checksum differs: %s' % (label, path))
            return str(path), actual
        for teacher in teachers:
            teacher['checkpoint'], teacher['sha256'] = pinned(teacher['checkpoint'], teacher.get('sha256'), 'teacher')
        config['student'], config['student_sha256'] = pinned(config['student'], config.get('student_sha256'), 'student')
    if config.get('student_expansion'):
        if config.get('continuation'):
            raise ValueError('Student structure expansion requires a new weights-only task')
        import torch
        from sc2shop.gpu.student_expansion import expand
        source=Path(config['student']);source_hash=sha(source)
        expanded,receipt=expand(torch.load(source,map_location='cpu',weights_only=False,mmap=True),**config['student_expansion'])
        target=runtime/'models/expanded-student.pt';target.parent.mkdir(parents=True,exist_ok=True)
        torch.save(expanded,target)
        receipt.update(source=str(source),source_sha256=source_hash,checkpoint=str(target),sha256=sha(target))
        write(runtime/'STUDENT_EXPANSION.json',receipt)
        config.update(student=str(target),student_sha256=receipt['sha256'],width=expanded['architecture']['width'])
    if config.get('continuation'):
        if sha(config['continuation'])!=config['continuation_sha256']:
            raise ValueError('Registered continuation checkpoint checksum differs')
        import torch
        resumed=torch.load(config['continuation'],map_location='cpu',weights_only=False)
        from sc2shop.gpu.hero_scope import validate_model_scope
        validate_model_scope(resumed['model'],{})
        required={'model','jax_learner','worlds','router_locked','router_scales','numpy_rng','torch_rng','cuda_rng'}
        if not required<=resumed.keys():raise ValueError('Distillation continuation requires complete saved state')
        if resumed['teachers']!=config['teachers']:raise ValueError('Continuation teachers differ')
    config.update(root=request['root'], storage_root=request['storage_root'], run_name=request['name'],
                  hours=request['hours'], learner_gpu=plan['gpus'][0]['uuid'], learner_cpus=plan['learner_cpus'])
    if request.get('jax_deps'): config['jax_deps'] = request['jax_deps']
    if 'teacher_run_name' not in config:
        config['teacher_run_name'] = request['name'].replace('-distill-', '-eval-', 1)
    environment = load_environment(runtime, config['environment'])
    from sc2shop.rl.evaluation_sampling import default_budget
    config['evaluation_episodes'] = default_budget(environment)
    environment_path = runtime/'configs/training/launch-environment.json'; write(environment_path, environment)
    config['environment'] = environment_path.relative_to(runtime).as_posix()
    path = runtime/'configs/training/launch-distillation.json'; write(path, config)
    write(runtime/'PREFLIGHT.json', dict(passed=True, teachers=teachers, student_width=config['width'],
          initialization='full-state-continuation' if config.get('continuation') else 'pretrained-weights', backend=config['backend']))
    seal(runtime, 'cuda-jax-distillation')
    return path


def run(runtime, config):
    """Execute a prepared runtime; called inside the frozen runtime."""
    kind = check_seal(runtime)
    if kind == 'cuda-jax-ppo':
        from sc2shop.gpu.rl_run import run as train
        return train(Path(runtime), read(config))
    if kind == 'cuda-jax-distillation':
        from sc2shop.gpu.merged_distillation import run as distill
        return distill(Path(runtime), read(config))
    raise ValueError('Unknown runtime kind: '+kind)
