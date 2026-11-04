"""Detached, bounded fault recovery for one run; never kills a live learner."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from .gpu import read, write

MAX_RESTARTS = 3
TERMINAL = {'completed', 'paused', 'stopped'}


def process_ref(pid):
    import psutil
    try:
        p = psutil.Process(pid)
        return dict(pid=p.pid, created=p.create_time()) if p.status() != psutil.STATUS_ZOMBIE else None
    except psutil.NoSuchProcess:
        return None


def running(ref):
    return bool(ref and process_ref(ref['pid']) == ref)


@contextmanager
def operation_lock(run, name='.resume-operation.lock', *, wait=False):
    import fcntl
    with (Path(run)/name).open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        yield


def event(run, kind, **values):
    with (Path(run)/'auto_recovery/events.jsonl').open('a', encoding='utf8') as log:
        log.write(json.dumps(dict(time=time.time(), event=kind, **values), ensure_ascii=False)+'\n')


def target_for(run, launcher_pid=None):
    from .resume import current_runtime
    status = read(run/'status.json')
    if status.get('host', socket.gethostname()) != socket.gethostname():
        raise ValueError('Recovery must run on the learner host')
    runtime = str(current_runtime(run))
    dispatch = run/'resume_dispatch.json'
    if dispatch.exists():
        target = read(dispatch)
        # A dispatched launcher may not yet have updated launch.json.
        if running(target.get('launcher')) or target['runtime'] == runtime:
            return target
    learner = process_ref(status['pid']) if status.get('pid') else None
    if launcher_pid is None and learner:
        import psutil
        parent = psutil.Process(learner['pid']).parent()
        if parent and any('start.py' in x or 'continue.py' in x for x in parent.cmdline()):
            launcher_pid = parent.pid
    return dict(runtime=runtime, learner=learner,
                launcher=process_ref(launcher_pid) if launcher_pid else None)


def schedule(source, root, run, max_restarts=MAX_RESTARTS, launcher_pid=None):
    """Idempotently attach without changing frozen learner code or resetting the count."""
    source, root, run = map(Path, (source, root, run))
    if max_restarts not in range(1, MAX_RESTARTS+1):
        raise ValueError('Automatic recovery allows 1 to 3 attempts per run')
    (run/'auto_recovery').mkdir(exist_ok=True)
    with operation_lock(run, '.auto-recovery-setup.lock', wait=True):
        path = run/'auto_recovery/status.json'
        state = read(path) if path.exists() else {}
        if running(state.get('watcher')):
            return state
        target = target_for(run, launcher_pid)
        kind = read(Path(target['runtime'])/'RUNTIME.json')['kind']
        if kind not in ('cuda-jax-ppo', 'cuda-jax-distillation'):
            raise ValueError('Automatic recovery requires a CUDA training run')
        status = read(run/'status.json')
        state.update(root=str(root), run=str(run), source=str(source), target=target,
                     max_restarts=max_restarts, attempts_used=state.get('attempts_used', 0),
                     phase='watching', attached_at=time.time(), kind=kind)
        busy = any(running(target.get(k)) for k in ('learner', 'launcher'))
        fresh = status.get('heartbeat', 0) >= target.get('started_at', 0)
        learner = target.get('learner')
        own_status = fresh and (not busy or (learner and status.get('pid') == learner['pid']))
        if own_status and status.get('phase') in TERMINAL:
            state.update(phase='finished', reason=status['phase']); write(path, state)
            return state
        write(path, state)
        event(run, 'attached', attempts_used=state['attempts_used'], target=target)
        (run/'logs').mkdir(exist_ok=True)
        with (run/'logs/auto-recovery.log').open('ab') as log:
            worker = subprocess.Popen([sys.executable, '-m', 'sc2shop.launching.auto_recovery', str(run)],
                cwd=source, env=dict(os.environ, PYTHONPATH=str(source)), stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        # The worker waits for this setup lock before reading its state.
        state['watcher'] = process_ref(worker.pid)
        write(path, state)
        return state


def deadline_for(run, status):
    control = run/'training_control.json'
    parameters = read(control).get('parameters', {}) if control.exists() else {}
    deadline = parameters.get('deadline', status.get('deadline', 0))
    return deadline if deadline is not None or status.get('budget_mode') == 'updates' else 0


def refresh_target(run, state):
    path = run/'resume_dispatch.json'
    if path.exists():
        dispatched = read(path)
        if dispatched['runtime'] != state['target']['runtime']:
            state['target'] = dispatched
            event(run, 'launcher_changed', target=dispatched)
    target = state['target']
    path = run/'continuation_process.json'
    if not target.get('learner') and path.exists():
        process = read(path)
        if process['runtime'] == target['runtime']:
            target['learner'] = process_ref(process['pid'])
    return any(running(target.get(k)) for k in ('learner', 'launcher'))


def failure_evidence(run, state, status):
    evidence = dict(status=status, target=state['target'])
    evaluation = run/'evaluation_status.json'
    if evaluation.exists(): evidence['evaluation_status'] = read(evaluation)
    capture = run/'cuda_faults/latest.json'
    if capture.exists():
        record = read(capture)
        learner = state['target'].get('learner') or {}
        if record.get('pid') == learner.get('pid', status.get('pid')):
            evidence['cuda_fault_capture'] = record
    logs = list((run/'logs').glob('*.log'))
    # Initial launch logs live outside the run directory.
    for launch in (Path(state['root'])/'launches').glob('*/status.json'):
        try: record = read(launch)
        except (OSError, ValueError): continue
        if record.get('run') == str(run): logs.append(launch.with_name('start.log'))
    evidence['log_tails'] = {}
    for path in logs:
        if not path.exists() or path.name == 'auto-recovery.log': continue
        with path.open('rb') as log:
            log.seek(max(0, path.stat().st_size-16384))
            evidence['log_tails'][str(path)] = log.read().decode('utf8', errors='replace')
    return evidence


def recover(run, state, deadline):
    """Reuse the validated full-state resume path, without hours or code migration."""
    from . import resume
    from .jobs import resource_plan
    defaults = read(Path(state['source'])/'configs/launch/defaults.json')
    kind = 'distill' if state['kind'] == 'cuda-jax-distillation' else 'train'
    filename = 'launch-distillation.json' if kind == 'distill' else 'launch-gpu-rl.json'
    config = Path(state['target']['runtime'])/'configs/training'/filename
    failed = set(state.get('failed_gpu_uuids', ()))
    if config.exists():
        gpu = read(config).get('learner_gpu')
        if gpu: failed.add(gpu)
    state['failed_gpu_uuids'] = sorted(failed)
    write(run/'auto_recovery/status.json', state)
    request = dict(kind=kind, root=state['root'], lock_root=state['root'],
        reserved_gpus=defaults['reserved_gpus'], selected_gpus=None, selected_cpus=None,
        deprioritized_gpu_uuids=state['failed_gpu_uuids'],
        minimum_gpu_memory_mb=defaults['minimum_gpu_memory_mb'],
        minimum_available_ram_gb=defaults['minimum_available_ram_gb'][kind],
        minimum_free_disk_gb=defaults['minimum_free_disk_gb'])
    plan = resource_plan(request)
    policy = dict(prefer_untried_gpu=True, failed_gpu_uuids=state['failed_gpu_uuids'],
                  selected_gpu_uuids=[g['uuid'] for g in plan['gpus']])
    policy['reused_failed_gpu'] = any(g in failed for g in policy['selected_gpu_uuids'])
    event(run, 'recovery_resources', **policy)
    report = resume.prepare(state['root'], run, plan)
    resume.start(state['root'], run, report)
    return report


def finish(run, state, reason):
    state.update(phase='finished', reason=reason, finished_at=time.time())
    status = read(run/'status.json')
    path = run/'auto_recovery'/('attempt-%02d.json' % state['attempts_used'])
    if status.get('phase') in TERMINAL and path.exists():
        attempt = read(path)
        if attempt.get('resume', {}).get('runtime') == state['target']['runtime']:
            attempt.update(outcome=status['phase'], finished_at=time.time(), status=status)
            write(path, attempt)
    if status.get('phase') == 'failed':
        write(run/'auto_recovery/terminal_failure.json', failure_evidence(run, state, status))
    event(run, 'finished', reason=reason, attempts_used=state['attempts_used'])
    return False


def tick(run, state):
    """One observation/recovery decision, split out for fault-injection tests."""
    status = read(run/'status.json')
    busy = refresh_target(run, state)
    if (run/'auto_recovery/user_stop.json').exists():
        return finish(run, state, 'user_stop')
    # During a new launch status.json can still describe the previous process.
    learner = state['target'].get('learner')
    fresh = status.get('heartbeat', 0) >= state['target'].get('started_at', 0)
    own_status = fresh and (not busy or (learner and status.get('pid') == learner['pid']))
    if own_status and status.get('phase') in TERMINAL:
        return finish(run, state, status['phase'])
    if busy:
        state['phase'] = 'waiting_for_exit' if own_status and status.get('phase') == 'failed' else 'watching'
        state['last_update'] = status.get('update')
        attempt_path = run/'auto_recovery'/('attempt-%02d.json' % state['attempts_used'])
        if own_status and status.get('phase') != 'failed' and state.get('pending_attempt') and status.get('update', 0) > state['pending_attempt']['failed_update']:
            attempt = read(attempt_path)
            if attempt.get('resume', {}).get('runtime') == state['target']['runtime']:
                attempt.update(outcome='progressing', verified_at=time.time(), status=status)
                verification = run/'resume_verification.json'
                if verification.exists(): attempt['resume_verification'] = read(verification)
                budget_clock = run/'resume_budget_clock.json'
                if budget_clock.exists(): attempt['budget_activation'] = read(budget_clock)
                write(attempt_path, attempt)
                event(run, 'progressing', attempt=state['attempts_used'], update=status['update'])
                state.pop('pending_attempt')
        return True
    if not fresh or status.get('phase') not in TERMINAL | {'failed'}:
        status = dict(status, previous_phase=status.get('phase'), phase='failed',
                      error='Learner and launcher exited without a current terminal status',
                      detected_by='auto_recovery', heartbeat=time.time())
        write(run/'status.json', status)
    if state['attempts_used']:
        path = run/'auto_recovery'/('attempt-%02d.json' % state['attempts_used'])
        if path.exists():
            previous = read(path)
            if previous.get('resume', {}).get('runtime') == state['target']['runtime'] and previous.get('outcome') != 'runtime_failed':
                previous.update(outcome='runtime_failed', exited_at=time.time(), exit_status=status)
                write(path, previous)
    deadline = deadline_for(run, status)
    if status.get('user_requested_stop'):
        return finish(run, state, 'user_stop')
    if state['attempts_used'] >= state['max_restarts']:
        return finish(run, state, 'attempt_limit')
    if not (run/'latest.pt').is_file():
        return finish(run, state, 'no_full_checkpoint')
    if time.time() < state.get('next_attempt_at', 0):
        state['phase'] = 'backoff'; return True
    try:
        with operation_lock(run):
            if refresh_target(run, state): return True  # manual resume won the race
            status = read(run/'status.json'); deadline = deadline_for(run, status)
            if (run/'auto_recovery/user_stop.json').exists():
                return finish(run, state, 'user_stop')
            if status.get('budget_mode') != 'updates':
                from .resume import recovery_budget
                budget = recovery_budget(run)
                if budget['remaining_seconds'] <= 0:
                    return finish(run, state, 'training_budget_exhausted')
                deadline = time.time()+budget['remaining_seconds']
            state['attempts_used'] += 1
            number = state['attempts_used']
            state.update(phase='recovering', pending_attempt=dict(failed_update=status.get('update', -1)))
            write(run/'auto_recovery/status.json', state)  # durable before any launch
            attempt = dict(attempt=number, started_at=time.time(), deadline=deadline,
                           failure=failure_evidence(run, state, status), outcome='starting')
            path = run/'auto_recovery'/('attempt-%02d.json' % number)
            write(path, attempt); event(run, 'attempt', attempt=number, deadline=deadline)
            try:
                report = recover(run, state, deadline)
                state['target'] = read(run/'resume_dispatch.json')
                attempt.update(outcome='dispatched', resume=report, dispatched_at=time.time())
                state['phase'] = 'watching'
            except Exception as error:
                attempt.update(outcome='launch_failed', error=str(error), finished_at=time.time())
                state.update(phase='backoff', next_attempt_at=time.time()+30*number)
                event(run, 'launch_failed', attempt=number, error=str(error))
            write(path, attempt)
    except BlockingIOError:
        state['phase'] = 'waiting_for_manual_resume'
    return True


def watch(run):
    run = Path(run); path = run/'auto_recovery/status.json'
    # A second watcher cannot recover the same run concurrently.
    try:
        with operation_lock(run, '.auto-recovery.lock'):
            with operation_lock(run, '.auto-recovery-setup.lock', wait=True):
                state = read(path)
            try:
                while True:
                    keep = tick(run, state)
                    state['heartbeat'] = time.time(); write(path, state)
                    if not keep: break
                    time.sleep(5)
            except Exception as error:
                state.update(phase='error', error=str(error), finished_at=time.time())
                write(path, state); event(run, 'watcher_error', error=str(error)); raise
    except BlockingIOError:
        return


if __name__ == '__main__': watch(sys.argv[1])
