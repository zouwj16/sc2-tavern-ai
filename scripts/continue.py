"""Control an existing CUDA PPO run: python scripts/continue.py resume|stop|extend|status --run NAME.

resume  restart a stopped run from latest.pt (model, Adam, RNG, worlds, clock); its
        saved remaining active-time budget determines a new deadline. --hours adds a new budget. --current-code overlays
        committed sc2shop/scripts on the run's runtime (protocol-compatible fixes only).
stop    ask the learner to save, run its closing evaluation and exit.
extend  move a running learner's deadline by --hours.
status  learner status and the published control plan.

--run is a run name inside the default storage pool, or a run path (relative paths are inside --root).
On Windows the command uploads committed HEAD and runs on the configured SSH host.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = p.add_subparsers(dest='command', required=True)
    for name in ('resume', 'stop', 'extend', 'status', 'recover'):
        c = commands.add_parser(name)
        c.add_argument('--run', required=True)
        c.add_argument('--root', help='data root on the CUDA host')
        remote = c.add_mutually_exclusive_group()
        remote.add_argument('--remote', action='store_true'); remote.add_argument('--local', action='store_true')
        if name == 'recover':
            c.add_argument('--max-restarts', type=int, choices=range(1, 4), default=3)
        if name in ('resume', 'extend'): c.add_argument('--hours', type=float, required=name == 'extend')
        if name == 'resume':
            c.add_argument('--max-restarts', type=int, choices=range(1, 4), default=3)
            c.add_argument('--deadline', type=float, help='restore an existing absolute deadline after a configuration fault; no new budget or entropy reset')
            c.add_argument('--after-completion', action='store_true', help='queue one continuation after the current learner completes normally')
            c.add_argument('--current-code', action='store_true', help='overlay committed sc2shop/scripts on the runtime')
            c.add_argument('--fault-capture',choices=['metadata','boundary','sync'],help='PPO fault evidence mode; older runtimes also need --current-code')
            c.add_argument('--evaluation-seconds', type=float, help='wall-clock evaluation interval for resumed distillation')
            c.add_argument('--reset-replay', action='store_true', help='resume distillation without loading historical replay samples')
            c.add_argument('--clear-cycle-limit', action='store_true', help='resume distillation for --hours without its earlier fixed-cycle study limit')
            c.add_argument('--migration', choices=['ordered-role-ids-v1','pending-reward-ids-v1'], help='explicit full-state observation/parameter migration using current code')
            c.add_argument('--gpus', help='physical GPU index; default selects an idle device')
            c.add_argument('--cpus', help='one logical representative per physical core')
            c.add_argument('--dry-run', action='store_true', help='check the run and resources only')
    return p


def run_path(root, value, defaults):
    path = Path(value)
    return Path(root)/(path if len(path.parts) > 1 else Path(defaults['storage_root'])/path)


def resume(a, root, run, defaults):
    from sc2shop.launching import resume as resuming
    from sc2shop.launching.jobs import resource_plan
    request = dict(kind='train', root=str(root), lock_root=str(root), reserved_gpus=defaults['reserved_gpus'],
        selected_gpus=[int(v) for v in a.gpus.split(',')] if a.gpus else None,
        selected_cpus=[int(v) for v in a.cpus.split(',')] if a.cpus else None,
        minimum_gpu_memory_mb=defaults['minimum_gpu_memory_mb'],
        minimum_available_ram_gb=defaults['minimum_available_ram_gb']['train'],
        minimum_free_disk_gb=defaults['minimum_free_disk_gb'])
    deadline = resuming.deadline_for(run, a.hours, a.deadline)
    plan = resource_plan(request)
    if a.dry_run: return dict(phase='planned', run=str(run), deadline=deadline, resources=plan)
    report = resuming.prepare(root, run, plan, a.hours, a.current_code, ROOT, a.migration,
                              clear_cycle_limit=a.clear_cycle_limit, evaluation_seconds=a.evaluation_seconds,
                              reset_replay=a.reset_replay, deadline=a.deadline,fault_capture=a.fault_capture)
    return dict(report, phase='running', pid=resuming.start(root, run, report))


def remote(a, defaults):
    from start import upload, remote_command
    host = defaults['remote']; root = a.root or defaults['root']
    staged = upload(host, root, uuid.uuid4().hex, ())
    arguments = [host['python'], staged+'/scripts/continue.py', a.command, '--local', '--run', a.run, '--root', root]
    for key in ('hours', 'deadline', 'gpus', 'cpus', 'migration', 'evaluation_seconds', 'max_restarts','fault_capture'):
        if getattr(a, key, None) is not None: arguments += ['--'+key.replace('_', '-'), str(getattr(a, key))]
    arguments += ['--'+k.replace('_', '-') for k in ('current_code', 'dry_run', 'after_completion', 'clear_cycle_limit', 'reset_replay') if getattr(a, k, False)]
    return subprocess.call(remote_command(host, arguments))


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'): stream.reconfigure(encoding='utf8')
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ['_run']:
        p = argparse.ArgumentParser(); p.add_argument('--root'); p.add_argument('--run'); p.add_argument('--report')
        b = p.parse_args(argv[1:])
        from sc2shop.launching.resume import run_resumed, read
        return run_resumed(b.root, b.run, read(b.report))
    a = parser().parse_args(argv)
    from sc2shop.launching.jobs import read
    from sc2shop.launching.settings import load_defaults
    defaults = load_defaults(ROOT, a.root)
    try:
        if a.remote or (os.name == 'nt' and not a.local):
            if not defaults.get('remote'): raise ValueError('Configure remote in .sc2-local.json, or use --local on the CUDA host')
            return remote(a, defaults)
        root = Path(a.root or defaults['root']); run = run_path(root, a.run, defaults)
        control = [sys.executable, str(ROOT/'scripts/training/training_control.py'), '--run', str(run)]
        if a.command == 'resume' and a.after_completion:
            if a.fault_capture is not None:raise ValueError('--fault-capture requires a stopped PPO resume')
            if a.clear_cycle_limit:raise ValueError('--clear-cycle-limit requires an already stopped run')
            if a.dry_run or a.migration: raise ValueError('Deferred resume supports --hours with current code only')
            from sc2shop.launching.deferred_resume import schedule
            result = schedule(ROOT,root,run,a.hours,a.gpus,a.cpus)
        elif a.command == 'resume':
            from sc2shop.launching.auto_recovery import operation_lock, schedule
            if a.dry_run:
                result = resume(a, root, run, defaults)
            else:
                with operation_lock(run):
                    result = resume(a, root, run, defaults)
                    (run/'auto_recovery/user_stop.json').unlink(missing_ok=True)
                    schedule(ROOT, root, run, a.max_restarts)
        elif a.command == 'recover':
            from sc2shop.launching.auto_recovery import schedule
            result = schedule(ROOT, root, run, a.max_restarts)
        elif a.command == 'stop':
            from sc2shop.launching.resume import stop
            stop(run); result = dict(phase='stopping', run=str(run))
        elif a.command == 'extend': return subprocess.call(control+['--extend-hours', str(a.hours)])
        else: return subprocess.call(control+['--status'])
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return 0
    except (ValueError, OSError, subprocess.CalledProcessError, RuntimeError) as error:
        print('Refused: '+str(error), file=sys.stderr); return 2


if __name__ == '__main__': sys.exit(main())
