"""Drive existing scalar hot controls on frozen learners without restarting them."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from sc2shop.rl.parameter_schedule import normalize,value_at
from sc2shop.rl.monitoring import atomic_json


def read(path):return json.loads(Path(path).read_text('utf8'))


def tick(job, state, now, publish):
    """Reuse the scalar publisher, preserving unrelated controls and manual changes."""
    state.setdefault('groups',{})
    for row in job['groups']:
        name=row['name'];previous=state['groups'].get(name,{})
        if previous.get('phase') in ('completed','overridden'):continue
        run=Path(row['run']);planfile=run/'training_control.json'
        plan=read(planfile) if planfile.exists() else dict(version=1,revision=0,parameters={})
        parameter=job['parameter'];spec=job['spec']
        current=plan['parameters'].get(parameter)
        if 'value' in previous and current!=previous['value']:
            state['groups'][name]=dict(previous,phase='overridden',observed=current)
            continue
        end=min(row['deadline'],row['started']+spec['seconds'])
        # Anchor to the original stage start and finish by its unchanged deadline.
        effective=dict(spec,seconds=end-row['started'])
        value=value_at(effective,row['started'],now)
        try:
            published=publish(run,parameter,value,plan['revision'])
        except subprocess.CalledProcessError as exc:
            state['groups'][name]=dict(previous,phase='retrying',error=exc.stderr)
            continue
        state['groups'][name]=dict(phase='completed' if now>=end else 'running',
            value=value,revision=published['plan']['revision'],published_at=now,
            started=row['started'],deadline=end)
    state['updated_at']=now
    return all(x.get('phase') in ('completed','overridden') for x in state['groups'].values()) and len(state['groups'])==len(job['groups'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job',type=Path,required=True)
    p.add_argument('--state',type=Path,required=True)
    p.add_argument('--interval',type=float,default=30)
    a=p.parse_args();job=read(a.job)
    normalize({job['parameter']:job['spec']})
    state=read(a.state) if a.state.exists() else {}
    def publish(run,parameter,value,revision):
        result=subprocess.run([sys.executable,str(ROOT/'scripts/training/training_control.py'),
            '--run',str(run),'--'+parameter,str(value),'--expected-revision',str(revision)],
            capture_output=True,text=True,check=True)
        return json.loads(result.stdout)
    while True:
        done=tick(job,state,time.time(),publish)
        atomic_json(a.state,state)
        if done:break
        remaining=[x['deadline']-time.time() for x in state['groups'].values() if x.get('phase')=='running']
        time.sleep(max(.1,min(a.interval,min(remaining,default=a.interval))))


if __name__=='__main__':main()
