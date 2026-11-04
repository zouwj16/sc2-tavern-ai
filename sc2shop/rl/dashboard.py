"""Read-only localhost monitor. No dependency on a live training interpreter."""
import argparse
import csv
import gzip
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from urllib.parse import parse_qs, urlparse, unquote
from ..env import ACTION_RULES
from .dashboard_history import HistoryStore, continuation_status, progress_origin, relative_progress
from .dashboard_transport import ChartTransport


def read_json(path, default=None):
    try: return json.loads(path.read_text(encoding='utf8'))
    except (OSError, ValueError): return default


def read_lines(path, limit=1500):
    try:
        with path.open(encoding='utf8') as file: lines = deque(file, maxlen=limit)
    except OSError: return []
    result = []
    for line in lines:
        try: result.append(json.loads(line))
        except ValueError: pass  # A concurrent append can leave one incomplete tail.
    return result


def host_resources():
    """Host counters, independent of the dashboard's CPU affinity or threads."""
    if sys.platform.startswith('linux'):
        cpu = [float(v) for v in Path('/proc/stat').read_text().splitlines()[0].split()[1:9]]
        # user/nice already contain guest time; the first eight fields exclude
        # the separate guest counters. iowait is idle, matching CPU utilization.
        total, idle = sum(cpu), cpu[3] + cpu[4]
        memory = {key:int(value.split()[0]) for key,value in
                  (line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())}
        ram_total = memory['MemTotal'] / 1048576
        ram_used = (memory['MemTotal'] - memory['MemAvailable']) / 1048576
    else:
        import psutil
        cpu = psutil.cpu_times()
        total = sum(cpu) - getattr(cpu, 'guest', 0.) - getattr(cpu, 'guest_nice', 0.)
        idle = cpu.idle + getattr(cpu, 'iowait', 0.)
        memory = psutil.virtual_memory()
        ram_total, ram_used = memory.total/1073741824, memory.used/1073741824
    return (total, idle), dict(cpu_count=os.cpu_count(), ram_used_gb=ram_used,
                              ram_total_gb=ram_total, ram_percent=100.*ram_used/ram_total)


class Data:
    def __init__(self, root):
        self.root = Path(root).resolve(); self.lock = threading.Lock()
        self.hardware_cache = {}; self.hardware_at = 0.
        self.cpu_sample = None
        self.history = HistoryStore(self.root)

    def path(self, name):
        path = (self.root/name).resolve()
        if path == self.root or self.root not in path.parents: raise ValueError('Invalid run path')
        return path

    def runs(self):
        return self.history.runs()

    def live(self, names):
        # High-frequency polling reads only small atomic status files, never
        # rescans trajectory logs or evaluates model checkpoints.
        return dict(now=time.time(), runs=[dict(name=name,
                    status=relative_progress(continuation_status(self.path(name)),
                                             progress_origin(read_json(self.path(name)/'launch.json',{})))) for name in names])

    def hardware(self):
        with self.lock:
            if time.time()-self.hardware_at < 5: return self.hardware_cache
            output = dict(sampled_at=time.time(), gpus=[])
            try:
                # Requests run on different threads. Store host-wide counters
                # ourselves; cpu_percent() would restart its baseline per thread.
                (total, idle), memory = host_resources()
                previous, self.cpu_sample = self.cpu_sample, (total, idle)
                percent = (100. * (1. - (idle-previous[1])/(total-previous[0]))
                           if previous and total > previous[0] else None)
                output.update(cpu_percent=min(100., max(0., percent)) if percent is not None else None,
                              **memory)
            except (ImportError, OSError): pass
            try:
                command = ['nvidia-smi','--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu','--format=csv,noheader,nounits']
                result = subprocess.run(command, capture_output=True, text=True, timeout=2,
                                        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                if result.returncode == 0:
                    def number(value):
                        try: return float(value)
                        except ValueError: return None  # Some devices report N/A.
                    output['gpus'] = sorted([dict(index=int(index), name=name.strip(),
                        percent=number(util), used_mb=number(used), total_mb=number(total), temperature=number(temp))
                        for index,name,util,used,total,temp in csv.reader(result.stdout.splitlines(),skipinitialspace=True)],
                        key=lambda gpu:gpu['index'])
            except (OSError, ValueError, subprocess.TimeoutExpired): pass
            self.hardware_at, self.hardware_cache = time.time(), output
            return output

    def snapshot(self, name):
        path = self.path(name)
        if not path.is_dir(): raise ValueError('Run not found')
        rows = read_lines(path/'metrics.jsonl')
        status = read_json(path/'status.json', {})
        evaluations = read_lines(path/'evaluations.jsonl')
        # Results survive learner failures and include evaluator errors.
        known = {(e.get('suite'),e.get('update')) for e in evaluations}
        for file in sorted((path/'eval_results').glob('*.json')):
            item = read_json(file)
            if item and (item.get('suite'),item.get('update')) not in known: evaluations.append(item)
        evaluations.sort(key=lambda x:x.get('steps',0))
        episodes = [e for row in rows for e in row.get('episodes',[])][-200:]
        latest = rows[-1] if rows else {}
        alerts = []
        schema = read_json(path/'schema.json', {})
        if schema and schema.get('action_rules') != ACTION_RULES:
            alerts.append('旧动作规则存在已知入口或条件错误（早期版本还开放了白板直接换位）：本次运行的模型与分数不能作为修复后规则的有效结果，需要从头训练。')
        active = status.get('phase') not in ('completed','failed','interrupted',None)
        if active and time.time()-status.get('heartbeat',0) > 30: alerts.append('训练心跳超过 30 秒未更新，请检查进程或长耗时步骤。')
        if status.get('phase') == 'failed': alerts.append('训练已报错；失败轨迹已保留。')
        if latest.get('kl_early_stop'): alerts.append('本次 PPO 更新达到 KL 阈值，已提前停止优化。')
        if latest.get('explained_variance') is not None and latest['explained_variance'] < 0: alerts.append('价值解释方差低于 0：当前价值预测弱于常数预测，请结合训练阶段观察。')
        if latest.get('optimizer_batches') == 0: alerts.append('本轮没有完成梯度更新。')
        failures = [e for e in evaluations if e.get('status') == 'failed']
        if failures: alerts.append('有评估失败记录；失败样本没有计成零分或从成功率中隐藏。')
        charts = [{k:v for k,v in r.items() if k not in ('episodes','evaluation')} for r in rows]
        tests = {n:read_json(path/('test_'+n+'.json')) for n in ('policy','greedy','random')}
        return dict(run=name, now=time.time(), status=status, config=read_json(path/'config.json',{}),
                    manifest=read_json(path/'manifest.json',{}), metrics=charts, evaluations=evaluations,
                    eval_status=read_json(path/'eval_status.json',{}), best=read_json(path/'best_validation.json',{}),
                    episodes=episodes, alerts=alerts, hardware=self.hardware(), tests=tests,
                    history_limit=1500, failure=read_json(path/'failure.json'),live_rules=read_json(path/'live_rules_status.json'))


STORAGE_ROOT = re.compile(r'runs(-[A-Za-z0-9_-]+)?')
RESCAN_SECONDS = 10


def storage_roots(parent):
    """Every budget pool under ``parent``: directories named ``runs`` or ``runs-*``."""
    parent = Path(parent)
    return sorted(str(path.resolve()) for path in parent.iterdir()
                  if path.is_dir() and STORAGE_ROOT.fullmatch(path.name)) if parent.is_dir() else []


class MultiRootData:
    """Read independently budgeted run roots without symlinks or cross-root writes.

    ``scan`` folders are re-listed every few seconds, so a storage root created
    after the dashboard started is shown without restarting it.
    """
    def __init__(self, roots, scan=()):
        self.fixed = [str(Path(r).resolve()) for r in roots]
        self.scan = [Path(p).resolve() for p in scan]
        self.by_root, self.scanned_at, self.lock = {}, 0., threading.Lock()
        self.history = self
        self.refresh(force=True)

    def refresh(self, force=False):
        with self.lock:
            if not force and time.time()-self.scanned_at < RESCAN_SECONDS:
                return
            roots = list(dict.fromkeys(self.fixed + [root for parent in self.scan for root in storage_roots(parent)]))
            for root in roots:
                if root not in self.by_root:
                    self.by_root[root] = Data(root)
            self.sources = [self.by_root[root] for root in roots]
            self.scanned_at = time.time()

    def owner(self, name):
        if not name or Path(name).name != name or name in ('.', '..'):
            raise ValueError('Invalid run name')
        for force in (False, True):
            self.refresh(force)
            matches = [source for source in self.sources if source.path(name).is_dir()]
            if matches:
                break
        if len(matches) != 1:
            raise ValueError('Run missing or name is ambiguous across roots')
        return matches[0]

    def runs(self, separate_stages=False):
        self.refresh()
        rows = [row for source in self.sources for row in source.history.runs(separate_stages)]
        if len({row['name'] for row in rows}) != len(rows):
            raise ValueError('Duplicate run names across roots')
        return sorted(rows, key=lambda row:(-(row['started'] or 0), row['name']))

    def live(self, names):
        return dict(now=time.time(), runs=[self.owner(name).live([name])['runs'][0] for name in names])

    def snapshot(self, name):
        return self.owner(name).snapshot(name)

    def hardware(self):
        return self.sources[0].hardware() if self.sources else {}

    def _compare(self, names, stages, chart=False):
        if len(names)>12: raise ValueError('Select at most twelve trajectories')
        groups = {}
        for name in names: groups.setdefault(self.owner(name), []).append(name)
        rows = []
        for source, group in groups.items():
            method = source.history.compare_stages if stages else source.history.compare
            rows.extend(method(group,chart=chart)['trajectories'])
        rows.sort(key=lambda row:names.index(row['name']))
        result = dict(now=time.time(), trajectories=rows, complete_history=True)
        if stages: result['separate_stages']=True
        return result

    def compare(self, names, chart=False):
        return self._compare(names, False, chart)

    def compare_stages(self, names, chart=False):
        return self._compare(names, True, chart)


def make_server(root, port=8767, extra_roots=(), data=None, transport=None, scan=()):
    if data is None:
        roots = ([root] if root else []) + list(extra_roots)
        data = MultiRootData(roots, scan) if scan or len(roots) > 1 else Data(roots[0])
    if transport is None:transport = ChartTransport()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_): pass
        def do_GET(self):
            parsed = urlparse(self.path)
            try:
                if parsed.path == '/':
                    body = Path(__file__).with_name('dashboard.html').read_bytes(); mime = 'text/html; charset=utf-8'
                elif parsed.path == '/dashboard.js':
                    body = Path(__file__).with_name('dashboard_compare.js').read_bytes(); mime = 'text/javascript; charset=utf-8'
                elif parsed.path == '/unit-assets.js':
                    body = (Path(__file__).parents[1]/'web/unit_assets.js').read_bytes(); mime = 'text/javascript; charset=utf-8'
                elif parsed.path.startswith('/assets/'):
                    from .display_assets import file, units
                    name = unquote(parsed.path[len('/assets/'):])
                    if name not in {v.get('file') for v in units().values()}:
                        self.send_error(404); return
                    body = file(name).read_bytes(); mime = 'image/png'
                elif parsed.path in ('/api/hero-portraits', '/hero-portraits.jpg'):
                    from .display_assets import file
                    name = 'hero-portraits.json' if parsed.path.startswith('/api/') else 'hero-portraits.jpg'
                    body = file(name).read_bytes(); mime = 'application/json' if name.endswith('.json') else 'image/jpeg'
                elif parsed.path == '/api/runs':
                    separate=parse_qs(parsed.query).get('stages',['0'])[0]=='1'
                    body = json.dumps(data.history.runs(separate_stages=separate)).encode(); mime = 'application/json'
                elif parsed.path == '/api/live':
                    names = [name for name in parse_qs(parsed.query).get('names',[''])[0].split(',') if name]
                    payload = data.live(names)
                    payload['hardware'] = data.hardware()
                    body = json.dumps(payload, allow_nan=False).encode(); mime = 'application/json'
                elif parsed.path == '/api/run':
                    name = parse_qs(parsed.query).get('name',[''])[0]
                    body = json.dumps(data.snapshot(name), ensure_ascii=False, allow_nan=False).encode('utf8'); mime = 'application/json; charset=utf-8'
                elif parsed.path in ('/api/compare', '/api/chart-data'):
                    names = parse_qs(parsed.query).get('names',[''])[0].split(',')
                    compare=data.history.compare_stages if parse_qs(parsed.query).get('stages',['0'])[0]=='1' else data.history.compare
                    payload = compare([name for name in names if name],chart=parsed.path=='/api/chart-data')
                    payload['hardware'] = data.hardware()
                    if parsed.path == '/api/chart-data':
                        cursors = json.loads(parse_qs(parsed.query).get('cursors',['{}'])[0])
                        if not isinstance(cursors,dict) or any(not isinstance(v,str) for v in cursors.values()):
                            raise ValueError('Invalid history cursors')
                        payload = transport.encode(payload,cursors,parse_qs(parsed.query).get('stages',['0'])[0]=='1',
                                                   parse_qs(parsed.query).get('compact',['0'])[0]=='1')
                    body = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',',':')).encode('utf8'); mime = 'application/json; charset=utf-8'
                else: self.send_error(404); return
                compressed = len(body) >= 4096 and any(
                    part.strip() == 'gzip' for part in self.headers.get('Accept-Encoding','').split(','))
                if compressed: body = gzip.compress(body, compresslevel=1, mtime=0)
                self.send_response(200); self.send_header('Content-Type',mime)
                self.send_header('Vary','Accept-Encoding')
                if compressed: self.send_header('Content-Encoding','gzip')
                self.send_header('Cache-Control','public, max-age=86400' if parsed.path=='/hero-portraits.jpg' else 'no-store'); self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass  # The browser can leave while a refresh is being written.
            except FileNotFoundError:
                self.send_error(404)
            except (ValueError, OSError):
                self.send_error(400, 'Unable to read training history')
    server=ThreadingHTTPServer(('127.0.0.1',port), Handler)
    server.dashboard_data,server.dashboard_transport=data,transport
    return server


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs'); parser.add_argument('--port',type=int,default=8767)
    parser.add_argument('--extra-runs', action='append', default=[])
    parser.add_argument('--scan', action='append', default=[], type=Path,
                        help='folder whose runs and runs-* storage roots are all shown, including ones created later')
    parser.add_argument('--standby-port',type=int)
    parser.add_argument('--activate-file',type=Path)
    args = parser.parse_args()
    from sc2shop.launching.settings import apply_environment
    for root in args.scan:
        os.environ.update(apply_environment(root))
    if (args.standby_port is None)!=(args.activate_file is None):parser.error('Supply both standby port and activation file')
    if not (args.runs or args.extra_runs or args.scan):args.runs='runs'
    server = make_server(args.runs,args.standby_port if args.standby_port is not None else args.port,args.extra_runs,scan=args.scan)
    print('Training dashboard: http://127.0.0.1:'+str(server.server_port), flush=True)
    try:
        if args.activate_file is not None:
            server.timeout=.2
            while not args.activate_file.exists():server.handle_request()
            data,transport=server.dashboard_data,server.dashboard_transport
            server.server_close()
            server=make_server(args.runs,args.port,args.extra_runs,data,transport,args.scan)
            print('Activated warmed dashboard: http://127.0.0.1:'+str(server.server_port),flush=True)
        from .net_objective import preserve_active
        net_stop=threading.Event()
        threading.Thread(target=preserve_active,args=(server.dashboard_data,net_stop),daemon=True).start()
        try:server.serve_forever()
        finally:net_stop.set()
    except KeyboardInterrupt: pass
    finally: server.server_close()


if __name__ == '__main__': main()
