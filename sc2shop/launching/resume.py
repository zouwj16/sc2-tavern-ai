"""Resume a stopped CUDA PPO run from its last full checkpoint.

The checkpoint holds the model, Adam, RNG, worlds, live rules and training clock,
so the run keeps its curve and counters. Fault recovery reconstructs its
deadline from the saved remaining active-time budget without restarting annealing.
``current_code`` overlays committed ``sc2shop``/``scripts`` on the copied runtime
for a protocol-compatible code migration.
"""
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time

from .gpu import check_seal, jax_environment, read, seal, sha, write

ROOT = Path(__file__).resolve().parents[2]
LAUNCH_CONFIG = 'configs/training/launch-gpu-rl.json'
EVALUATOR_FILES = ('evaluation_request.json', 'evaluation_status.json', 'evaluation_stop.json', 'evaluation-pending.pt')


def current_runtime(run):
    return Path(read(Path(run)/'launch.json')['runtime'])


def alive(run):
    """True while the status is not final, the heartbeat is fresh and the recorded learner process exists."""
    status = read(Path(run)/'status.json')
    if status.get('phase') in ('completed', 'failed', 'paused') or time.time()-status.get('heartbeat', 0) >= 600: return False
    # A crashed learner on this host is resumable without waiting out the heartbeat.
    from .auto_recovery import process_ref
    return status.get('host') != socket.gethostname() or process_ref(status['pid']) is not None


def publish_deadline(run, deadline, entropy=None):
    """Publish through the revisioned control writer; it overrides any earlier live deadline."""
    command=[sys.executable, str(ROOT/'scripts/training/training_control.py'), '--run', str(run),
             '--deadline', str(deadline)]
    if entropy is not None:command+=['--entropy',str(entropy)]
    subprocess.run(command, check=True)


def deadline_for(run, hours=None, deadline=None):
    """Refuse a live run and return the deadline the resumed learner should use."""
    if alive(run): raise ValueError('Run is still training; stop it first (continue.py stop)')
    if deadline is not None:
        if hours is not None or not math.isfinite(deadline) or deadline <= time.time():
            raise ValueError('Restored deadline must be in the future and cannot be combined with --hours')
        return deadline
    status = read(Path(run)/'status.json')
    if hours is not None:
        if hours <= 0: raise ValueError('--hours must be positive')
        return time.time()+hours*3600
    if status.get('budget_mode') == 'updates':
        if status.get('phase') == 'completed': raise ValueError('The run completed its update budget; pass --hours to extend it')
        return status.get('deadline')
    budget = recovery_budget(run)
    if budget['remaining_seconds'] <= 0:
        raise ValueError('The training budget is exhausted; pass --hours to extend it')
    return time.time()+budget['remaining_seconds']


def recovery_budget(run):
    """Read the actual saved clock, never the later pre-crash status counter."""
    import torch
    from sc2shop.gpu.training_budget import remaining_plan
    run = Path(run); runtime = current_runtime(run)
    kind = read(runtime/'RUNTIME.json')['kind']
    config = read(runtime/('configs/training/launch-distillation.json' if kind=='cuda-jax-distillation' else LAUNCH_CONFIG))
    saved = torch.load(run/'latest.pt', map_location='cpu', mmap=True, weights_only=False)
    control=read(run/'training_control.json') if (run/'training_control.json').exists() else None
    stop_receipt=run/'auto_recovery/user_stop.json'
    if stop_receipt.exists():
        stopped=read(stop_receipt)
        if 'recovery_control' in stopped:control=stopped['recovery_control']
    return remaining_plan(config, saved, read(run/'status.json'),
        control,
        read(run/'resume_budget_clock.json') if (run/'resume_budget_clock.json').exists() else None)


def checkpoint_update(path):
    import torch
    return int(torch.load(path, map_location='cpu', mmap=True, weights_only=False)['update'])


def set_aside_rolled_back(run, backup, update):
    """Move records of training the checkpoint rolls back into the resume backup.

    Optimizer rows after the checkpoint update and evaluations after it belong to
    training lost since the checkpoint; the learner also re-evaluates the
    checkpoint's update on start, and publishing over an evaluation with new cases
    is refused. Old final results are replaced at the next completion.
    """
    moved = []
    metrics = run/'metrics.jsonl'
    if metrics.exists():
        later = 0
        with metrics.open('rb') as source, (run/'metrics.jsonl.tmp').open('wb') as kept, (backup/'metrics.jsonl').open('wb') as lost:
            for line in source:
                try: keep = json.loads(line).get('update', -1) <= update
                except ValueError: keep = False   # torn last line of a crashed learner
                (kept if keep else lost).write(line); later += not keep
        (run/'metrics.jsonl.tmp').replace(metrics)
        if later: moved.append('metrics.jsonl (%d rows after u%d)' % (later, update))
    for path in sorted((run/'eval_results').glob('*_u*.json')):
        if int(path.stem.split('_u')[1]) >= update:
            (backup/'eval_results').mkdir(exist_ok=True); shutil.move(path, backup/'eval_results'/path.name)
            moved.append('eval_results/'+path.name)
    if (run/'final_results').exists():
        shutil.move(run/'final_results', backup/'final_results'); moved.append('final_results')
    if (run/'summary.json').exists():
        shutil.move(run/'summary.json', backup/'summary.json'); moved.append('summary.json')
    index = run/'evaluation_retention.json'
    if index.exists():
        retention = read(index)
        retention['compacted_through'] = min(retention.get('compacted_through', -1), update-1)
        write(index, retention)
    return moved


def prepare(root, run, plan, hours=None, current_code=False, source=None, migration=None, *, clear_cycle_limit=False, evaluation_seconds=None, reset_replay=False, deadline=None, fault_capture=None):
    """Copy the run's runtime, point it at the saved checkpoint and seal it."""
    root = Path(root); run = Path(run)
    restore_remaining = hours is None and deadline is None
    deadline = deadline_for(run, hours, deadline)
    status = read(run/'status.json')
    old = current_runtime(run); kind=check_seal(old)
    # Explicit --deadline is an operator override; normal fault recovery uses saved time.
    remaining = recovery_budget(run) if restore_remaining and status.get('budget_mode') != 'updates' else None
    if remaining is not None and not current_code and not (old/'sc2shop/gpu/training_budget.py').exists():
        raise ValueError('Remaining-time recovery requires --current-code once for this older runtime')
    distillation=kind=='cuda-jax-distillation'
    if not distillation:
        from sc2shop.rl.reference_policy import validate_resume
        validate_resume(run, read(old/LAUNCH_CONFIG).get('environment', {}))
    if fault_capture is not None:
        if distillation or fault_capture not in ('metadata','boundary','sync'):
            raise ValueError('--fault-capture requires PPO and a valid evidence mode')
        if not current_code and not (old/'sc2shop/gpu/fault_recorder.py').exists():
            raise ValueError('--fault-capture requires --current-code once for this older runtime')
    if reset_replay and (not distillation or not current_code):
        raise ValueError('--reset-replay requires distillation and --current-code')
    if evaluation_seconds is not None:
        if not distillation or not current_code or not math.isfinite(evaluation_seconds) or evaluation_seconds <= 0:
            raise ValueError('--evaluation-seconds requires distillation, --current-code and a positive finite interval')
    if clear_cycle_limit and (not distillation or hours is None):
        raise ValueError('--clear-cycle-limit requires distillation and an explicit --hours budget')
    launch_config='configs/training/launch-distillation.json' if distillation else LAUNCH_CONFIG
    stamp = time.strftime('%Y%m%d-%H%M%S')
    runtime = root/'releases'/(run.name+'-resume-'+stamp)
    backup = run/('resume-'+stamp); backup.mkdir()
    checkpoint = backup/'resume.pt'
    original=run/('final.pt' if distillation and status.get('phase')=='completed' else 'latest.pt')
    shutil.copy2(original, checkpoint)
    for name in ('status.json',)+EVALUATOR_FILES:
        if (run/name).exists():
            shutil.copy2(run/name, backup/name)
            if name != 'status.json': (run/name).unlink()
    moved = [] if distillation else set_aside_rolled_back(run, backup, checkpoint_update(checkpoint))
    shutil.copytree(old, runtime, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    if current_code or migration:
        from .jobs import copy_source
        with tempfile.TemporaryDirectory() as temp:
            copy_source(source, temp)
            for path in Path(temp).rglob('*'):
                relative = path.relative_to(temp)
                if path.is_file() and relative.parts[0] in ('sc2shop', 'scripts'):
                    target = runtime/relative; target.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(path, target)
            commit = read(Path(temp)/'SOURCE_SNAPSHOT.json')['commit']
        write(runtime/'MIGRATION_SOURCE.json', dict(previous_runtime=str(old), commit=commit))
        retired = runtime/'sc2shop/gpu/rl_evaluation.py'
        if not distillation and retired.exists():retired.unlink()
    config = read(runtime/launch_config)
    if not distillation:
        from .gpu import bind_scenario_bank
        bind_scenario_bank(config,runtime)
    if current_code:
        from sc2shop.rl.evaluation_sampling import default_budget
        if distillation:
            from sc2shop.distillation.environment import load_environment
            evaluation_profile = load_environment(runtime, config['environment'])
        else:
            evaluation_profile = config['environment']
        config['evaluation_episodes'] = default_budget(evaluation_profile)
        if not distillation:
            config['environment'].update(eval_episodes=config['evaluation_episodes'], eval_full_episodes=config['evaluation_episodes'])
    if fault_capture is not None:config['fault_capture']=fault_capture
    if remaining is not None:
        if not (runtime/'sc2shop/gpu/training_budget.py').exists():
            raise ValueError('Remaining-time recovery requires --current-code once for this older runtime')
        config['resume_total_training_seconds'] = remaining['total_seconds']
        deadline = time.time()+remaining['remaining_seconds']
    else:
        config.pop('resume_total_training_seconds', None)
    if current_code and not distillation:
        config.pop('evaluation_gpu',None)
        config.pop('evaluation_cpus',None)
        config.get('environment',{}).pop('evaluation_service_dir',None)
    if migration:
        if migration=='pending-reward-ids-v1':
            from sc2shop.gpu.pending_rewards import MIGRATION, migrate
        else:
            from sc2shop.gpu.role_ids import MIGRATION, migrate
        import torch
        if migration != MIGRATION: raise ValueError('Unknown observation migration: '+str(migration))
        original_state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        migrated = migrate(original_state, reset_replay=reset_replay) if migration=='pending-reward-ids-v1' else migrate(original_state)
        source_checkpoint = checkpoint
        checkpoint = backup/'migrated.pt'
        torch.save(migrated, checkpoint)
        config['architecture'] = migrated['architecture']
        config['environment']['gpu_observation_encoding'] = migrated['architecture']['observation_encoding']
        write(backup/'observation_migration.json', dict(migrated['observation_migration'],
            source_checkpoint=str(source_checkpoint), source_sha256=sha(source_checkpoint),
            migrated_checkpoint=str(checkpoint), migrated_sha256=sha(checkpoint)))
    config.update(resume_checkpoint=str(checkpoint), deadline=deadline, learner_gpu=plan['gpus'][0]['uuid'],
                  learner_cpus=plan['learner_cpus'], evaluation_cpus=plan['worker_cpus'],
                  rebase_reward_on_resume=bool(current_code))
    if hours is not None:
        config['hours'] = (status.get('training_seconds', 0)+hours*3600)/3600
        if not distillation:config['resume_entropy']=.01
    else:config.pop('resume_entropy',None)
    if distillation:
        config.update(continuation=str(checkpoint),continuation_sha256=sha(checkpoint),resume_stage=True)
        if hours is not None:config['hours']=hours
        config.pop('deadline',None)
        if hours is None:config['resume_deadline']=deadline
        else:config.pop('resume_deadline',None)
        if clear_cycle_limit:config.pop('max_cycles',None)
        if evaluation_seconds is not None:
            config['evaluation_seconds']=evaluation_seconds
            config.pop('evaluation_cycles',None)
        config['reset_replay']=reset_replay
    write(runtime/launch_config, config)
    seal(runtime, kind)
    if not distillation and deadline is not None:publish_deadline(run, deadline, entropy=.01 if hours is not None else None)
    report = dict(previous_runtime=str(old), runtime=str(runtime), checkpoint=str(checkpoint),
                  checkpoint_sha256=sha(checkpoint), deadline=deadline, previous_status=status,
                  current_code=current_code, migration=migration, clear_cycle_limit=clear_cycle_limit,
                  resources=plan, set_aside=moved,kind=kind,launch_config=launch_config,
                  evaluation_seconds=evaluation_seconds, reset_replay=reset_replay)
    report['fault_capture']=config.get('fault_capture')
    if remaining is not None: report['recovery_budget'] = remaining
    write(backup/'resume.json', report)
    return report


def start(root, run, report):
    """Detached launcher (current code) that holds the leases for the resumed learner."""
    from .auto_recovery import process_ref
    environment = dict(os.environ, PYTHONPATH=str(ROOT))
    with (Path(run)/'logs/resumed-training.log').open('ab') as log:
        process = subprocess.Popen([sys.executable, str(ROOT/'scripts/continue.py'), '_run', '--root', str(root),
            '--run', str(run), '--report', str(Path(report['checkpoint']).with_name('resume.json'))],
            cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    write(Path(run)/'resume_dispatch.json', dict(runtime=report['runtime'], launcher=process_ref(process.pid),
                                               learner=None, started_at=time.time()))
    return process.pid


def run_resumed(root, run, report):
    """The learner runs the copied runtime's own code; older runtimes predate this launcher."""
    from .resources import reserve
    runtime = Path(report['runtime']); config = runtime/report.get('launch_config',LAUNCH_CONFIG)
    with reserve(root, report['resources']) as leases:
        check_seal(runtime)
        launch = read(Path(run)/'launch.json'); launch['runtime'] = str(runtime); write(Path(run)/'launch.json', launch)
        module='merged_distillation' if report.get('kind')=='cuda-jax-distillation' else 'rl_run'
        code = 'import json,sys;from pathlib import Path;from sc2shop.gpu.'+module+' import run;run(Path(sys.argv[1]),json.load(open(sys.argv[2])))'
        child = subprocess.Popen([sys.executable, '-c', code, str(runtime), str(config)], cwd=runtime,
                                 env=jax_environment(root, runtime, read(config)), pass_fds=leases.descriptors)
        write(Path(run)/'continuation_process.json', dict(pid=child.pid, launcher_pid=os.getpid(), runtime=str(runtime),
                                                          deadline=report['deadline']))
        if child.wait(): raise RuntimeError('Resumed learner failed; see '+str(Path(run)/'logs/resumed-training.log'))


def stop(run, seconds=5):
    """Ask the learner to save, run its closing evaluation and exit at the next update."""
    if not alive(run): raise ValueError('Run is not training')
    control=Path(run)/'training_control.json'
    (Path(run)/'auto_recovery').mkdir(exist_ok=True)
    write(Path(run)/'auto_recovery/user_stop.json', dict(requested_at=time.time(),
        recovery_control=read(control) if control.exists() else None))
    if (current_runtime(run)/'configs/training/launch-distillation.json').exists():
        from .distillation_stop import stop_saved
        return stop_saved(run)
    publish_deadline(run, time.time()+seconds)
