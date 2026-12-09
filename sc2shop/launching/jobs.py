"""One request, one immutable source snapshot and one detached lifecycle worker."""
import hashlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
import uuid

from .gpu import read, sha, write

ROOT = Path(__file__).resolve().parents[2]


def committed_files(source, commit):
    """Committed sc2shop/scripts/configs blobs; other sessions' uncommitted work stays out."""
    archive = subprocess.run(['git', '-C', str(source), 'archive', '--format=tar', commit, '--',
                              'sc2shop', 'scripts', 'configs'], capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
        return {m.name: bundle.extractfile(m).read() for m in bundle if m.isfile()
                and '__pycache__' not in Path(m.name).parts and Path(m.name).suffix not in ('.pyc','.so','.pyd')}


def copy_source(source, target, extra=()):
    """Launches run committed code only: the checkout is shared with concurrent sessions.

    ``source`` is a Git checkout or an earlier snapshot (``SOURCE_SNAPSHOT.json``,
    verified file by file). ``extra`` lists repository-relative configs that must
    be committed and unchanged.
    """
    source, target = Path(source), Path(target)
    manifest = source/'SOURCE_SNAPSHOT.json'
    if manifest.exists():
        snapshot = read(manifest); commit = snapshot['commit']; contents = {}
        for name, expected in snapshot['files'].items():
            payload = (source/name).read_bytes()
            if hashlib.sha256(payload).hexdigest() != expected: raise ValueError('Source snapshot checksum differs: '+name)
            contents[name] = payload
    else:
        result = subprocess.run(['git','-C',str(source),'rev-parse','HEAD'], capture_output=True, text=True)
        if result.returncode: raise ValueError('Source must be a Git checkout or a launcher source snapshot')
        commit = result.stdout.strip()
        contents = committed_files(source, commit)
        changed = subprocess.run(['git','-C',str(source),'status','--porcelain','--',*extra],
                                 capture_output=True, text=True, check=True).stdout if extra else ''
        if changed or any(p not in contents for p in extra):
            raise ValueError('Launch configs must be committed; launches use HEAD only: '+', '.join(extra))
    for relative, data in contents.items():
        destination = target/relative; destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
    write(target/'SOURCE_SNAPSHOT.json', dict(commit=commit, files={p:sha(target/p) for p in sorted(contents)}))


def configs(request):
    return [request[k] for k in ('profile','distill_config','environment') if request.get(k)]


def make_request(options, defaults):
    from sc2shop import runs
    kind = options['kind']
    if options.get('student') and not options.get('rl_models'):
        raise ValueError('--student requires --rl-models')
    if options.get('allow_reserved_gpus') and not options.get('gpus'):
        raise ValueError('--allow-reserved-gpus requires explicit --gpus')
    root = Path(options.get('root') or defaults['root']).resolve()
    identifier = options.get('launch_id') or uuid.uuid4().hex
    # UTC+8 is the deployment/user timezone, independent of the host timezone.
    date = time.strftime('%Y%m%d', time.gmtime(time.time()+8*3600))
    lane = options.get('lane') or 'Z'
    request = dict(kind=kind, root=str(root), lock_root=str(root), launch_id=identifier, lane=lane,
        selected_gpus=options.get('gpus'), selected_cpus=options.get('cpus'),
        prepare_only=options.get('prepare_only',False),
        reserved_gpus=[] if options.get('allow_reserved_gpus') else defaults['reserved_gpus'],
        minimum_gpu_memory_mb=defaults['minimum_gpu_memory_mb'],
        minimum_available_ram_gb=defaults['minimum_available_ram_gb'][kind],
        minimum_free_disk_gb=defaults['minimum_free_disk_gb'])
    if defaults.get('jax_deps'): request['jax_deps'] = defaults['jax_deps']
    storage = Path(options.get('storage_root') or defaults['storage_root'])
    name = options.get('name') or 'race-%s-%s-%s-%d' % (lane.lower(), 'finetune' if kind == 'train' else 'distill',
                                                       date, int(identifier[:8], 16)+1)
    if kind == 'distill' and not options.get('name'):
        name = 'mixed-distill-%s-%d' % (date, int(identifier[:8], 16)+1)
    runs.parse(name)
    hours = options.get('hours')
    if kind == 'train':
        profile = options.get('profile') or defaults['profile']
        hours = defaults['hours'] if hours is None else hours
        request.update(profile=profile, initialization=options.get('initialization') or options['continuation'],
                       continuation=bool(options.get('continuation')),balanced_reward=options.get('balanced_reward',False),
                       distributional_value=options.get('distributional_value',False),
                       online_exit=options.get('online_exit',False))
        for key in ('lr', 'lr_final', 'race_guidance_hours', 'race_guidance_multiplier', 'exit_interval', 'exit_lr_scale', 'exit_beta'):
            if options.get(key) is not None: request[key] = options[key]
    else:
        hours = read(ROOT/options['distill_config']).get('hours', defaults['hours']) if hours is None else hours
        request.update(distill_config=options['distill_config'],base_only=options.get('base_only',False))
        if defaults.get('distillation'): request['distillation'] = defaults['distillation']
        if options.get('rl_models'):
            from .rl_models import parse_models
            request['rl_models'] = parse_models(options['rl_models'])
            if options.get('student'): request['student'] = options['student']
    if hours <= 0: raise ValueError('--hours must be positive')
    request.update(name=name, storage_root=storage.as_posix(), hours=hours)
    request['max_restarts'] = options.get('max_restarts')
    if request['max_restarts'] is None: request['max_restarts'] = defaults.get('max_restarts', 3)
    if request['max_restarts'] not in range(4): raise ValueError('Automatic recovery allows 0 to 3 attempts')
    return request


def resource_plan(request):
    import psutil
    from .resources import inspect_host, choose
    for label, available, required in (
        ('RAM',psutil.virtual_memory().available,request['minimum_available_ram_gb']*1024**3),
        ('disk',shutil.disk_usage(request['root']).free,request['minimum_free_disk_gb']*1024**3)):
        if available < required: raise ValueError('Not enough available %s: %.1f GiB required' % (label,required/1024**3))
    snapshot = inspect_host(request['reserved_gpus'], request['lock_root'])
    # Retry on an untried idle device before returning to a device on which
    # this run failed. Keep the normal availability/lease checks and allow a
    # single-GPU host to recover; this is a preference, not a hardware ban.
    failed = set(request.get('deprioritized_gpu_uuids', ()))
    if failed:
        snapshot = dict(snapshot, gpus=sorted(snapshot['gpus'], key=lambda gpu:gpu['uuid'] in failed))
    return choose(snapshot, request['kind'], request['selected_gpus'], request['selected_cpus'],
                  request['minimum_gpu_memory_mb'])


def targets(request):
    """Directories this request creates; any existing one refuses the launch."""
    root = Path(request['root'])
    return dict(run=root/request['storage_root']/request['name'], runtime=root/'releases'/request['name'])


def submit(request, dry_run=False, wait_seconds=180):
    root = Path(request['root']); control = root/'launches'/request['launch_id']
    if (control/'request.json').exists():
        if read(control/'request.json') != request: raise ValueError('Launch identifier belongs to another request')
    else:
        plan = resource_plan(request)
        paths = {k: str(v) for k, v in targets(request).items()}
        if any(Path(p).exists() for p in paths.values()):
            raise ValueError('Target already exists; use a new name (this entry never resumes or overwrites)')
        if dry_run: return dict(phase='planned', request=request, resources=plan, **paths)
        control.mkdir(parents=True, exist_ok=False)
        copy_source(ROOT, control/'source', configs(request))
        write(control/'request.json', request)
        write(control/'status.json', dict(phase='preparing', resources=plan, **paths,
                                          source_commit=read(control/'source/SOURCE_SNAPSHOT.json')['commit']))
        with (control/'worker.log').open('ab') as log:
            worker = subprocess.Popen([sys.executable, str(control/'source/scripts/start.py'), '_worker',
                '--request', str(control/'request.json')], cwd=control/'source', stdout=log,
                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        write(control/'worker.json', dict(pid=worker.pid))
    until = time.monotonic()+wait_seconds
    while True:
        status = read(control/'status.json')
        if status['phase'] in ('running','prepared','failed','completed') or time.monotonic() >= until:
            return dict(status, launch_id=request['launch_id'], control=str(control), log=str(control/'worker.log'))
        import psutil
        pid = read(control/'worker.json')['pid']
        if not psutil.pid_exists(pid): raise RuntimeError('Launch worker exited; inspect '+str(control/'worker.log'))
        time.sleep(1)


def worker(request_path):
    from .resources import reserve
    from . import gpu
    request_path = Path(request_path); control = request_path.parent; request = read(request_path)
    paths = targets(request); runtime = paths['runtime']
    status = read(control/'status.json'); status.update(pid=os.getpid(), started=time.time())
    child = None
    try:
        plan = resource_plan(request); status['resources']=plan; write(control/'status.json',status)
        with reserve(request['lock_root'], plan) as leases:
            os.sched_setaffinity(0,set(plan['learner_cpus']))
            runtime.parent.mkdir(parents=True,exist_ok=True)
            runtime.mkdir(); copy_source(ROOT, runtime)
            prepare = dict(train=gpu.prepare_train, distill=gpu.prepare_distill)[request['kind']]
            config_path = prepare(runtime, request, plan)
            if request['prepare_only']:
                status.update(phase='prepared',completed=time.time());write(control/'status.json',status);return
            command = [sys.executable, str(runtime/'scripts/start.py'), '_run', '--runtime', str(runtime), '--config', str(config_path)]
            environment = gpu.jax_environment(request['root'], runtime, read(config_path))
            with (control/'start.log').open('ab') as log:
                from .dashboard_publication import PublicationProbe
                run = paths.get('run'); publication = PublicationProbe(run) if run else None
                recovery_attached = False
                child=subprocess.Popen(command,cwd=runtime,env=environment,stdout=log,stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,pass_fds=leases.descriptors)
                try:
                    while child.poll() is None:
                        if run is None:
                            status.update(phase='running',child_pid=child.pid,heartbeat=time.time());write(control/'status.json',status)
                        elif (run/'run.json').exists() and (run/'status.json').exists():
                            if not recovery_attached and request.get('max_restarts', 3):
                                from .auto_recovery import schedule
                                schedule(ROOT, request['root'], run, request.get('max_restarts', 3), os.getpid())
                                recovery_attached = True
                            trainer=read(run/'status.json')
                            if trainer.get('phase') != 'failed':
                                status.update(phase='running',child_pid=child.pid,trainer_phase=trainer.get('phase'),heartbeat=time.time())
                                status['dashboard_publication']=publication.poll()
                                write(control/'status.json',status)
                        time.sleep(1)
                finally:
                    # Even a monitoring error must not release leases under a live task.
                    if child.poll() is None: child.wait()
                if not recovery_attached and run and (run/'status.json').exists() and (run/'launch.json').exists() and request.get('max_restarts', 3):
                    from .auto_recovery import schedule
                    schedule(ROOT, request['root'], run, request.get('max_restarts', 3), os.getpid())
                if child.returncode: raise RuntimeError('Task process failed; inspect '+str(control/'start.log'))
            status.update(phase='completed',completed=time.time());write(control/'status.json',status)
    except BaseException:
        status.update(phase='failed',completed=time.time(),error=traceback.format_exc())
        write(control/'status.json',status)
        raise
