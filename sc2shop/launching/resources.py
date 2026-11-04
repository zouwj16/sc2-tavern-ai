"""Inspect the current host and reserve physical cores and GPUs without eviction."""
from contextlib import ExitStack, contextmanager
import csv
import io
import os
from pathlib import Path
import subprocess


def output(arguments):
    return subprocess.run(arguments, check=True, capture_output=True, text=True).stdout


class Leases(dict):
    """GPU handles plus every resource descriptor to inherit across exec."""
    descriptors = ()


def inspect_host(reserved_gpus=(), lock_root=None):
    import psutil
    if not hasattr(os, 'sched_getaffinity'):
        raise ValueError('Launch on the Linux CUDA host, or use --remote from this computer')
    allowed = os.sched_getaffinity(0)
    cores = {}
    for row in csv.reader(io.StringIO(output(['lscpu', '-p=CPU,CORE,SOCKET,NODE']))):
        if not row or row[0].startswith('#'): continue
        cpu, core, socket, node = map(int, row)
        if cpu in allowed:
            entry = cores.setdefault((socket, core), dict(cpus=[], node=node))
            entry['cpus'].append(cpu)
    if not cores: raise ValueError('No physical CPU topology available')
    devices = []
    for row in csv.reader(io.StringIO(output(['nvidia-smi',
            '--query-gpu=index,uuid,memory.free,pci.bus_id', '--format=csv,noheader,nounits']))):
        index, uuid, memory, bus = [part.strip() for part in row]
        bus = bus.lower(); domain, rest = bus.split(':', 1)
        node_path = Path('/sys/bus/pci/devices')/(domain[-4:]+':'+rest)/'numa_node'
        node = int(node_path.read_text()) if node_path.exists() else -1
        devices.append(dict(index=int(index), uuid=uuid, free_mb=int(memory), node=node,
                            reserved=int(index) in reserved_gpus, pids=[]))
    busy_cpus = set()
    for row in csv.reader(io.StringIO(output(['nvidia-smi',
            '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits']))):
        if len(row) != 2: continue
        uuid, pid = row[0].strip(), int(row[1])
        for device in devices:
            if device['uuid'] == uuid: device['pids'].append(pid)
        try:
            process = psutil.Process(pid)
            # A launch worker owns the cores of every process it starts.
            for ancestor in process.parents():
                if any('scripts/start.py' in arg for arg in ancestor.cmdline()):
                    process = ancestor
                    break
            for child in [process, *process.children(recursive=True)]:
                try: affinity = child.cpu_affinity()
                except psutil.NoSuchProcess: continue
                # An unpinned process (e.g. another user's job) claims no particular core.
                if len(affinity) < (psutil.cpu_count() or 0): busy_cpus.update(affinity)
        except psutil.NoSuchProcess: pass
    snapshot = dict(gpus=devices, cores=[dict(key=list(key), **value) for key, value in sorted(cores.items())],
                    busy_cpus=sorted(busy_cpus))
    if lock_root:
        import fcntl
        def locked(path):
            if not path.exists(): return False
            with path.open('a') as handle:
                try: fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError: return True
            return False
        for device in devices:
            device['locked'] = locked(Path(lock_root)/('gpu%d.lock' % device['index']))
        for core in snapshot['cores']:
            if locked(Path(lock_root)/'.launch-locks'/('cpu-%s-%s.lock' % tuple(core['key']))):
                busy_cpus.update(core['cpus'])
        snapshot['busy_cpus'] = sorted(busy_cpus)
    return snapshot


# Sampling, training and evaluation share the learner process and its two cores.
CORES_PER_GPU = dict(train=2, distill=2)


def choose(snapshot, kind, selected=None, cpus=None, minimum_memory_mb=8192):
    """Idle GPUs and free physical cores for one CUDA job; never evicts an owner.

    ``train`` and ``distill`` take one GPU. Learner cores come first, then evaluation cores.
    """
    devices = snapshot['gpus']
    if selected is not None:
        if len(selected) != 1:
            raise ValueError('%s requires exactly one GPU' % kind)
        by_index = {g['index']: g for g in devices}
        if any(index not in by_index for index in selected): raise ValueError('Unknown GPU index')
        devices = [by_index[index] for index in selected]
    else:
        devices = [g for g in devices if not g['reserved'] and not g['pids'] and not g.get('locked')
                   and g['free_mb'] >= minimum_memory_mb][:1]
    if not devices or any(g['reserved'] or g['pids'] or g.get('locked') or g['free_mb'] < minimum_memory_mb for g in devices):
        raise ValueError('Not enough idle, unreserved GPUs with at least %d MiB free; no running job was changed'
                         % minimum_memory_mb)
    needed = CORES_PER_GPU[kind]*len(devices)
    busy = set(snapshot['busy_cpus'])
    cores = [c for c in snapshot['cores'] if not busy.intersection(c['cpus'])]
    if cpus is not None:
        if len(cpus) != needed or len(set(cpus)) != needed:
            raise ValueError('%s requires %d distinct physical cores' % (kind, needed))
        chosen = [c for c in cores if set(c['cpus']).intersection(cpus)]
        if len(chosen) != needed or any(len(set(c['cpus']).intersection(cpus)) != 1 for c in chosen):
            raise ValueError('Requested CPUs overlap a running job, contain SMT siblings, or are unavailable')
        representatives = list(cpus)
    else:
        cores.sort(key=lambda c: (c['node'] != devices[0]['node'], c['node'], min(c['cpus'])))
        chosen = cores[:needed]
        if len(chosen) != needed:
            raise ValueError('Need %d free physical cores, found %d; no existing affinity was changed'
                             % (needed, len(chosen)))
        representatives = [min(c['cpus']) for c in chosen]
    return dict(gpus=devices, physical_cores=[c['key'] for c in chosen], cpus=representatives,
                learner_cpus=representatives[:2], worker_cpus=representatives[2:])


@contextmanager
def reserve(root, plan):
    """Nonblocking locks; partial acquisition always unwinds without touching owners."""
    import fcntl
    root = Path(root); folder = root/'.launch-locks'; folder.mkdir(exist_ok=True)
    with ExitStack() as stack:
        gpu_files = Leases()
        descriptors = []
        items = [(root/('gpu%d.lock' % g['index']), g['index']) for g in plan['gpus']]
        items += [(folder/('cpu-%s-%s.lock' % tuple(key)), None) for key in plan['physical_cores']]
        for path, index in sorted(items, key=lambda item: str(item[0])):
            handle = stack.enter_context(path.open('a'))
            try: fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError('Resource already reserved: '+str(path)) from None
            if index is not None: gpu_files[index] = handle
            descriptors.append(handle.fileno())
        gpu_files.descriptors = tuple(descriptors)
        yield gpu_files
