"""Stop the original online distiller at an already durable update boundary.

The first merged runtime did not read deadline controls. Do not rewrite its
sealed code: suspend immediately after atomic checkpoint publication, verify
all completed updates are in that checkpoint, then terminate the old process.
"""
import json
from pathlib import Path
import signal
import time


def stop_saved(run,timeout=180):
    import psutil
    import torch
    from .gpu import read,write
    run=Path(run)
    runtime=read(run/'launch.json')['runtime']
    candidates=[]
    for process in psutil.process_iter(['cmdline']):
        command=process.info['cmdline'] or []
        original='_run' in command and any(x.endswith('scripts/start.py') for x in command)
        resumed='-c' in command and any('from sc2shop.gpu.merged_distillation import run' in x for x in command)
        if runtime in command and (original or resumed):
            candidates.append(process)
    if len(candidates)!=1:raise ValueError('Expected one original distillation learner')
    process=candidates[0];checkpoint=run/'latest.pt'
    stamp=checkpoint.stat().st_mtime_ns
    until=time.monotonic()+timeout
    while time.monotonic()<until and process.is_running():
        if checkpoint.stat().st_mtime_ns==stamp:
            time.sleep(.05);continue
        process.send_signal(signal.SIGSTOP)
        stopped=False
        try:
            saved=torch.load(checkpoint,map_location='cpu',mmap=True,weights_only=False)
            with (run/'metrics.jsonl').open('rb') as stream:
                stream.seek(max(0,(run/'metrics.jsonl').stat().st_size-16384))
                latest=json.loads(stream.read().splitlines()[-1])
            if saved['update']!=latest['update']:
                stamp=checkpoint.stat().st_mtime_ns
                continue
            if saved['steps']!=latest['steps']:raise ValueError('Saved sample count differs')
            receipt=dict(passed=True,pid=process.pid,update=saved['update'],steps=saved['steps'],
                checkpoint=str(checkpoint),completed_updates_lost=0,method='durable-checkpoint-boundary')
            process.terminate();process.send_signal(signal.SIGCONT)
            process.wait(timeout=20);stopped=True
            write(run/'distillation-stop.json',receipt)
            status=read(run/'status.json');status.update(phase='paused',heartbeat=time.time())
            write(run/'status.json',status)
            return receipt
        finally:
            if not stopped and process.is_running():process.send_signal(signal.SIGCONT)
    raise TimeoutError('No new durable distillation checkpoint boundary; learner left running')
