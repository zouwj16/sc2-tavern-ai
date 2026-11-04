"""One CPU launch core for shared GPU7 diagnostics; no worker processes."""
def performance_plan(snapshot, root, gpu=None):
    if gpu is None:
        return diagnostic_plan(snapshot, root)
    from sc2shop.launching.resources import choose
    plan=choose(snapshot,'train',selected=[gpu])
    plan['worker_cpus']=plan['cpus'][2:]
    return plan


def diagnostic_plan(snapshot, root):
    import fcntl
    import psutil
    from pathlib import Path
    gpu=next(g for g in snapshot['gpus'] if g['index']==7)
    whole={cpu for core in snapshot['cores'] for cpu in core['cpus']}
    pinned=set(); unpinned=[]
    # Whole-host affinity is permission to schedule, not exclusive ownership of
    # all cores. Follow the evaluator's shared-unpinned diagnostic convention.
    for device in snapshot['gpus']:
        for pid in device['pids']:
            try:
                process=psutil.Process(pid)
                for child in [process,*process.children(recursive=True)]:
                    affinity=set(child.cpu_affinity())
                    if affinity>=whole: unpinned.append(child.pid)
                    else: pinned.update(affinity)
            except psutil.NoSuchProcess:
                continue
    for core in sorted(snapshot['cores'], key=lambda c:c['node']!=gpu['node']):
        if pinned.intersection(core['cpus']):continue
        path=Path(root)/'.launch-locks'/('cpu-%s-%s.lock'%tuple(core['key']))
        if path.exists():
            with path.open('a') as handle:
                try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
        return dict(gpus=[],physical_cores=[core['key']],learner_cpus=[min(core['cpus'])],worker_cpus=[],
                    shared_diagnostic_gpu=7,shared_unpinned_pids=sorted(set(unpinned)))
    raise RuntimeError('No unlocked CPU core outside pinned jobs')
