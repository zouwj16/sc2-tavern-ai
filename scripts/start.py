"""One-command CUDA jobs: python scripts/start.py train|distill|status [options].

train    PPO from GPU weights, or --continuation full state in a new timed stage
distill  online multi-teacher distillation (routed teachers -> one student)
status   inspect an earlier launch by --launch-id

On a Linux CUDA host the command runs directly. With ``remote`` set in
configs/launch/defaults.json, Windows uploads committed HEAD to that SSH host. Every job copies committed source into a sealed
runtime and holds GPU/CPU leases until it exits.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FORWARDED = ('root', 'name', 'lane', 'hours', 'gpus', 'cpus', 'storage_root', 'initialization', 'continuation', 'profile',
             'wait_seconds', 'max_restarts', 'student', 'lr', 'lr_final', 'race_guidance_hours', 'race_guidance_multiplier',
             'exit_interval', 'exit_lr_scale', 'exit_beta')
FLAGS = ('dry_run', 'prepare_only', 'json', 'allow_reserved_gpus', 'base_only', 'balanced_reward', 'distributional_value', 'online_exit')


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = p.add_subparsers(dest='kind', required=True)
    commands.add_parser('menu', help='choose a job interactively')
    for kind in ('train', 'distill', 'status'):
        c = commands.add_parser(kind)
        c.add_argument('--root', help='data root on the CUDA host')
        remote = c.add_mutually_exclusive_group()
        remote.add_argument('--remote', action='store_true', help='upload committed HEAD and launch through the SSH host')
        remote.add_argument('--local', action='store_true', help='execute on this Linux CUDA host')
        c.add_argument('--launch-id', required=kind == 'status', help='request identifier; reuse it to inspect a launch')
        c.add_argument('--json', action='store_true', help='print the complete machine-readable plan/status')
        if kind == 'status': continue
        if kind == 'train':
            c.add_argument('--balanced-reward',action='store_true',help='use initialization router coefficients for card-race rewards, persistent reference KL and critic warmup')
            c.add_argument('--distributional-value',action='store_true',help='replace scalar critic with a 51-bin symlog distributional value head and enable Monte Carlo critic warmup')
            c.add_argument('--online-exit',action='store_true',help='enable GPU-resident batched stochastic PUCT online Expert Iteration alongside PPO')
            c.add_argument('--exit-interval',type=int,help='run one GPU PUCT search batch every N PPO updates (default 1)')
            c.add_argument('--exit-lr-scale',type=float,help='scale factor on current PPO learning rate for ExIt KL updates (default 0.25)')
            c.add_argument('--exit-beta',type=float,help='temperature multiplier on visit-shrunk PUCT Q advantages (default 4.0)')
            c.add_argument('--lr', type=float, help='override initial PPO learning rate (when --lr-final is omitted, holds constant)')
            c.add_argument('--lr-final', type=float, help='override final PPO learning rate for linear decay over --hours')
            c.add_argument('--race-guidance-hours', type=float, help='multiply non-lane card race rewards for the first N training hours, then restore to 1.0')
            c.add_argument('--race-guidance-multiplier', type=float, help='reward multiplier for non-lane races during --race-guidance-hours (default 0.5)')
        if kind == 'distill':
            c.add_argument('--base-only',action='store_true',help='distill only the four base teachers; keep all supported heroes')
        c.add_argument('--lane', choices=['P', 'Z', 'T', 'N'], default='Z', help='race lane used in default names')
        c.add_argument('--gpus', help='physical GPU indices, e.g. 3 or 0,1; default selects idle devices')
        c.add_argument('--allow-reserved-gpus', action='store_true', help='allow explicitly selected reserved GPUs when idle')
        c.add_argument('--cpus', help='one logical representative per physical core; default selects free cores')
        c.add_argument('--dry-run', action='store_true', help='check resources and print the request; nothing is written')
        c.add_argument('--prepare-only', action='store_true', help='prepare and seal the runtime, then exit')
        c.add_argument('--wait-seconds', type=float, default=180, help='wait for readiness; the worker continues after it')
        c.add_argument('--name', help='run name; generated automatically when omitted')
        c.add_argument('--hours', type=float, help='stage time including JAX compilation, initial evaluation and periodic services; runtime preparation and final evaluation are additional')
        c.add_argument('--storage-root', help='budget pool; relative paths are inside --root')
        c.add_argument('--max-restarts', type=int, choices=range(4), help='automatic full-state fault recovery attempts per run (default 3; 0 disables)')
        if kind == 'train':
            initial = c.add_mutually_exclusive_group(required=True)
            initial.add_argument('--initialization', help='GPU student checkpoint on the CUDA host (weights only)')
            initial.add_argument('--continuation', help='full CUDA PPO checkpoint for a new stage, preserving Adam/RNG/worlds')
            c.add_argument('--profile', help='repository-relative PPO profile')
        else:
            c.set_defaults(distill_config='configs/training/distill.json')
            c.add_argument('--rl-models', nargs='+', metavar='ROLE=MODEL',
                           help='one-command merge: T=... P=... Z=... N=...; run names use best.pt; optional swann/evolution/mengsk/tychus/mothership-core/reaper/infestor/kerrigan/archon/medic/overlord/disruptor overrides')
            c.add_argument('--student', help='student run/directory/checkpoint for --rl-models (default: approved pretrained student)')
    return p


def internal(argv):
    p = argparse.ArgumentParser(); p.add_argument('--request'); p.add_argument('--runtime'); p.add_argument('--config')
    mode = argv[0]; a = p.parse_args(argv[1:])
    if mode == '_worker':
        from sc2shop.launching.jobs import worker
        worker(a.request)
    else:
        from sc2shop.launching.gpu import run
        run(a.runtime, a.config)
    return 0


def remote_command(remote, arguments):
    return ['ssh', '-o', 'ConnectTimeout=15', '-p', str(remote['port']), remote['host'],
            ' '.join(shlex.quote(str(a)) for a in arguments)]


def show(result):
    phase = result['phase']
    print('阶段: '+dict(planned='资源检查通过', preparing='正在准备运行包', prepared='运行包已准备',
                       running='任务已启动', completed='任务已完成', failed='启动或运行失败').get(phase, phase))
    if result.get('launch_id'): print('启动编号: '+result['launch_id'])
    if phase == 'running' and 'dashboard_publication' in result:
        print('看板曲线: '+('接口验收通过' if result['dashboard_publication'].get('passed') else '尚待接口验收'))
    for key, label in [('source_commit', '源码提交 (HEAD)'), ('run', '任务目录'), ('output', '输出目录'),
                       ('runtime', '运行包'), ('log', '日志')]:
        if result.get(key): print(label+': '+result[key])
    resources = result.get('resources')
    if resources: print('资源: GPU '+','.join(str(g['index']) for g in resources['gpus'])+
                        ' / '+str(len(resources['physical_cores']))+' 个物理核心')
    if result.get('error'): print(result['error'])


def menu():
    print('1. PPO 微调\n2. 蒸馏\n3. 查看启动状态')
    choice = input('选择任务 [1–3]: ').strip()
    if choice == '3': return main(['status', '--launch-id', input('启动编号: ').strip()])
    if choice == '1':
        arguments = ['train', '--initialization', input('初始化检查点（服务器路径）: ').strip()]
    elif choice == '2':
        arguments = ['distill', '--rl-models']
        for role in ('T', 'P', 'Z', 'N'):
            arguments.append(role+'='+input(role+'族 RL 模型（run名、目录或.pt）: ').strip())
        arguments += shlex.split(input('专项替换（如 swann=run名；回车沿用默认专项老师）: '))
        student = input('学生底座（回车使用默认已训练学生）: ').strip()
        if student: arguments += ['--student', student]
    else: raise ValueError('请选择 1–3')
    if choice == '1':
        arguments += ['--lane', input('种族 P/Z/T/N（直接回车为 Z）: ').strip().upper() or 'Z']
    hours = input('训练时长（小时，直接回车用默认值）: ').strip()
    return main(arguments+(['--hours', hours] if hours else []))


def upload(remote, root, identifier, extras):
    """Upload committed HEAD as an immutable source snapshot; returns its remote directory."""
    from sc2shop.launching.jobs import copy_source
    with tempfile.TemporaryDirectory(prefix='sc2shop-launch-') as temp:
        temp = Path(temp); source = temp/'source'
        copy_source(ROOT, source, extras)
        archive = temp/'source.zip'
        with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as bundle:
            for path in source.rglob('*'):
                if path.is_file(): bundle.write(path, path.relative_to(source).as_posix())
        destination = root+'/cache/launch-source-'+identifier+'.zip'
        staged = root+'/sources/launch-source-'+identifier
        setup = 'from pathlib import Path;Path('+repr(root+'/cache')+').mkdir(parents=True,exist_ok=True)'
        subprocess.run(remote_command(remote, [remote['python'], '-c', setup]), check=True)
        subprocess.run(['scp', '-O', '-o', 'ConnectTimeout=15', '-P', str(remote['port']), str(archive),
                        remote['host']+':'+shlex.quote(destination)], check=True)
        setup = ('from pathlib import Path;from zipfile import ZipFile;p=Path('+repr(staged)+');'
                 'p.mkdir(parents=True,exist_ok=True);ZipFile('+repr(destination)+').extractall(p)')
        subprocess.run(remote_command(remote, [remote['python'], '-c', setup]), check=True)
    return staged


def run_remote(options, defaults):
    remote = defaults['remote']; root = options.get('root') or remote.get('root') or defaults['root']
    options = dict(options, root=root)
    identifier = options.get('launch_id') or uuid.uuid4().hex
    if options['kind'] == 'status':
        code = 'from pathlib import Path;print((Path('+repr(root)+')/"launches"/'+repr(identifier)+'/"status.json").read_text())'
        result = json.loads(subprocess.check_output(remote_command(remote, [remote['python'], '-c', code]), encoding='utf8'))
        result['launch_id'] = identifier
        print(json.dumps(result, ensure_ascii=False, indent=2)) if options.get('json') else show(result)
        return 1 if result['phase'] == 'failed' else 0
    extras = [options[k] for k in ('profile', 'distill_config') if options.get(k)]
    staged = upload(remote, root, identifier, extras)
    arguments = [remote['python'], staged+'/scripts/start.py', options['kind'], '--local', '--launch-id', identifier]
    for key in FORWARDED:
        if options.get(key) is not None: arguments += ['--'+key.replace('_', '-'), str(options[key])]
    if options.get('rl_models'): arguments += ['--rl-models', *options['rl_models']]
    arguments += ['--'+key.replace('_', '-') for key in FLAGS if options.get(key)]
    code = subprocess.call(remote_command(remote, arguments))
    if code: print('Launch identifier: '+identifier+'; inspect status before retrying. '
                   'A disconnected SSH session does not stop the worker.', file=sys.stderr)
    return code


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'): stream.reconfigure(encoding='utf8')
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ('_worker', '_run'): return internal(argv)
    a = parser().parse_args(argv); options = vars(a)
    from sc2shop.launching.jobs import make_request, submit, read
    from sc2shop.launching.settings import load_defaults
    defaults = load_defaults(ROOT, getattr(a, 'root', None))
    try:
        if options.get('student') and not options.get('rl_models'):
            raise ValueError('--student requires --rl-models')
        if options.get('rl_models'):
            from sc2shop.launching.rl_models import parse_models
            parse_models(options['rl_models'])
        if a.kind == 'menu': return menu()
        if a.remote or (os.name == 'nt' and not a.local):
            if not defaults.get('remote'): raise ValueError('No remote host in configs/launch/defaults.json; run on a Linux CUDA host with --local')
            return run_remote(options, defaults)
        if a.kind == 'status':
            result = read(Path(a.root or defaults['root'])/'launches'/a.launch_id/'status.json')
            result['launch_id'] = a.launch_id
        else:
            for key in ('gpus', 'cpus'):
                options[key] = None if not options[key] else [int(v) for v in options[key].split(',')]
            result = submit(make_request(options, defaults), a.dry_run, max(0, a.wait_seconds))
        print(json.dumps(result, ensure_ascii=False, indent=2)) if a.json else show(result)
        return 1 if result['phase'] == 'failed' else 0
    except (ValueError, OSError, subprocess.CalledProcessError, RuntimeError) as error:
        print('Launch refused: '+str(error), file=sys.stderr); return 2


if __name__ == '__main__': sys.exit(main())
