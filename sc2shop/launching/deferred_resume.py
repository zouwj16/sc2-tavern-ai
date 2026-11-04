"""Resume once after a specific running learner completes normally and exits."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from .gpu import read, write


def process_running(pid):
    path=Path('/proc')/str(pid)/'stat'
    return path.exists() and path.read_text().rsplit(')',1)[1].split()[0]!='Z'


def schedule(source, root, run, hours, gpus=None, cpus=None):
    source,root,run=map(Path,(source,root,run))
    if hours is None or not math.isfinite(hours) or hours<=0:
        raise ValueError('A deferred continuation requires positive finite --hours')
    process=read(run/'continuation_process.json')
    if not process_running(process['pid']):
        raise ValueError('No running continuation to wait for; resume directly')
    path=run/'deferred_resume.json'
    if path.exists() and read(path).get('phase') in ('waiting','launching'):
        raise ValueError('A continuation is already queued for this run')
    args=[sys.executable,str(source/'scripts/continue.py'),'resume','--local',
          '--root',str(root),'--run',str(run),'--hours',str(hours),'--current-code']
    for key,value in (('gpus',gpus),('cpus',cpus)):
        if value is not None:args+=['--'+key,str(value)]
    report=dict(id=uuid.uuid4().hex,phase='waiting',hours=hours,run=str(run),
                runtime=process['runtime'],learner_pid=process['pid'],
                launcher_pid=process['launcher_pid'],created_at=time.time(),command=args)
    write(path,report)
    with (run/'logs/deferred-resume.log').open('ab') as log:
        worker=subprocess.Popen([sys.executable,'-m','sc2shop.launching.deferred_resume',str(path)],
            cwd=source,env=dict(os.environ,PYTHONPATH=str(source)),stdin=subprocess.DEVNULL,
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    report['watcher_pid']=worker.pid
    # Worker owns the receipt once started; its PID is also stored separately.
    write(run/'deferred_resume_process.json',dict(pid=worker.pid,id=report['id']))
    return report


def wait_and_resume(path):
    path=Path(path);report=read(path);run=Path(report['run'])
    try:
        while True:
            if read(run/'launch.json')['runtime']!=report['runtime']:
                raise RuntimeError('Runtime changed while waiting; refusing a duplicate resume')
            status=read(run/'status.json')
            if status.get('phase')=='failed':raise RuntimeError('Learner failed; no automatic restart')
            busy=any(process_running(report[k]) for k in ('learner_pid','launcher_pid'))
            if not busy:
                if status.get('phase')!='completed':
                    raise RuntimeError('Learner exited without normal completion')
                break
            time.sleep(5)
        report.update(phase='launching',started_at=time.time());write(path,report)
        subprocess.run(report['command'],check=True)
        report.update(phase='dispatched',dispatched_at=time.time(),resume_command_succeeded=True)
        write(path,report)
    except BaseException as error:
        report.update(phase='failed',error=str(error),finished_at=time.time());write(path,report)
        raise


if __name__=='__main__':wait_and_resume(sys.argv[1])
