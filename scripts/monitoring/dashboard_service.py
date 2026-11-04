"""Deploy a warmed dashboard or open its configured SSH tunnel."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def fetch(port, route):
    with urllib.request.urlopen(f'http://127.0.0.1:{port}{route}', timeout=60) as response:
        return json.load(response)


def deploy(root, port, names):
    import psutil
    from sc2shop.launching.jobs import copy_source
    from sc2shop.launching.settings import apply_environment
    from sc2shop.launching.gpu import write
    root = Path(root).resolve()
    running = [p for p in psutil.process_iter(['cmdline']) if p.info['cmdline']
               and 'sc2shop.rl.dashboard' in p.info['cmdline'] and str(port) in p.info['cmdline']]
    if len(running) > 1: raise ValueError('Multiple dashboards own the deployment port')
    previous = None
    if running:
        previous = dict(command=running[0].cmdline(), cwd=running[0].cwd(), env=running[0].environ())
    runtime = root/'releases'/f'dashboard-{time.time_ns()}'
    copy_source(ROOT, runtime)
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0)); standby = probe.getsockname()[1]
    marker = root/'cache'/f'dashboard-activate-{time.time_ns()}'
    marker.parent.mkdir(parents=True, exist_ok=True)
    env = apply_environment(root)
    env['PYTHONPATH'] = str(runtime)
    args = [sys.executable, '-m', 'sc2shop.rl.dashboard', '--scan', str(root), '--port', str(port),
            '--standby-port', str(standby), '--activate-file', str(marker)]
    with (root/'dashboard.log').open('ab') as log:
        candidate = subprocess.Popen(args, cwd=runtime, env=env, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    switched = False
    try:
        for attempt in range(150):
            if candidate.poll() is not None: raise RuntimeError('Dashboard exited; see dashboard.log')
            try:
                rows = fetch(standby, '/api/runs'); break
            except OSError:
                if attempt == 149: raise
                time.sleep(.2)
        charts = {}
        for name in names:
            from urllib.parse import urlencode
            data = fetch(standby, '/api/chart-data?'+urlencode(dict(names=name)))
            item = data['trajectories'][0]
            if not item['evaluations']['count']: raise ValueError('Dashboard lost evaluations: '+name)
            charts[name] = item['history_coverage']
        if running:
            psutil.Process(candidate.pid).cpu_affinity(running[0].cpu_affinity())
            running[0].terminate(); running[0].wait(timeout=15); switched = True
        marker.write_text('activate', encoding='utf8')
        for attempt in range(100):
            try:
                fetch(port, '/api/runs'); break
            except OSError:
                if attempt == 99: raise
                time.sleep(.2)
    except BaseException:
        candidate.terminate(); candidate.wait(timeout=15)
        if switched:
            with (root/'dashboard.log').open('ab') as log:
                subprocess.Popen(previous['command'], cwd=previous['cwd'], env=previous['env'], stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        raise
    record = dict(passed=True, pid=candidate.pid, runtime=str(runtime), port=port, charts=charts)
    write(root/'cache/dashboard-deployment.json', record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['deploy', 'tunnel'])
    parser.add_argument('--root'); parser.add_argument('--port', type=int, default=18767)
    parser.add_argument('--run', action='append', default=[], help='run whose real chart must survive deployment')
    parser.add_argument('--local', action='store_true')
    args = parser.parse_args()
    from sc2shop.launching.settings import load_defaults
    defaults = load_defaults(ROOT, args.root)
    root = args.root or defaults['root']
    if args.action == 'tunnel':
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{args.port}/', timeout=5) as response:
                if '训练观测台' not in response.read().decode('utf8'): raise ValueError('Port belongs to another service')
            print(f'http://127.0.0.1:{args.port}'); return 0
        except OSError:
            pass
        remote = defaults['remote']
        folder = ROOT/'.local/dashboard-tunnel'; folder.mkdir(parents=True, exist_ok=True)
        (folder/'STOP').unlink(missing_ok=True)
        command = [sys.executable, str(ROOT/'scripts/monitoring/dashboard_tunnel.py'), '--host', remote['host'],
                   '--ssh-port', str(remote['port']), '--port', str(args.port), '--state-dir', str(folder)]
        with (folder/'guardian.log').open('ab') as log:
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        print(json.dumps(dict(pid=child.pid, url=f'http://127.0.0.1:{args.port}'))); return 0
    if os.name == 'nt' and not args.local:
        sys.path.insert(0, str(ROOT/'scripts'))
        from start import upload, remote_command
        remote = defaults['remote']
        staged = upload(remote, root, 'dashboard-'+str(time.time_ns()), ())
        command = [remote['python'], staged+'/scripts/monitoring/dashboard_service.py', 'deploy', '--local',
                   '--root', root, '--port', str(args.port)]
        for name in args.run: command += ['--run', name]
        return subprocess.call(remote_command(remote, command))
    print(json.dumps(deploy(root, args.port, args.run), ensure_ascii=False))
    return 0


if __name__ == '__main__': sys.exit(main())
