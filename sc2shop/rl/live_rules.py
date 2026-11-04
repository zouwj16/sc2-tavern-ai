"""Learner-side control plane: one file stat per update, no sampling file I/O."""
from collections import Counter
import json
from pathlib import Path
import time

from ..native.live_rules import empty_plan,normalize,effective,digest


def atomic(path,value):
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),'utf8');temporary.replace(path)


def stage(vector,document):
    if vector.pending:raise RuntimeError('Live rules require a completed rollout barrier')
    if not vector.parallel:
        return {str(i):slot.env.stage_live_rules(document) for i,slot in enumerate(vector.slots)}
    from multiprocessing.connection import wait
    from .sampling.vector import WorkerFailure
    for pipe in vector.pipes:pipe.send((None,'stage_live_rules',document))
    pending=set(range(len(vector.pipes)));active={}
    while pending:
        ready=wait([vector.pipes[i] for i in pending],vector.timeout)
        if not ready:raise TimeoutError('Live rule worker acknowledgment timed out')
        for pipe in ready:
            owner=vector.pipes.index(pipe);index,status,result=pipe.recv()
            if index is not None or status!='ok':raise WorkerFailure(result)
            active.update(result);pending.remove(owner)
    return active


class LiveRules:
    def __init__(self,run,config,checkpoint=None):
        from ..native.rules import load_rules
        self.rules=load_rules();self.run=Path(run);self.path=Path(config['live_rules_file'])
        if not self.path.is_absolute():self.path=self.run/self.path
        self.banned=set(config.get('banned_cards') or []);self.stamp=None;self.error=None
        saved=(checkpoint or {}).get('live_rules',{})
        self.plan=normalize(saved.get('plan',empty_plan()),self.rules)
        self.wanted=None;self.next_change=None;self.active={};self.last_update=0

    def event(self,kind,**data):
        with (self.run/'live_rules_events.jsonl').open('a',encoding='utf8') as stream:
            stream.write(json.dumps(dict(kind=kind,time=time.time(),**data),ensure_ascii=False,allow_nan=False)+'\n')

    def sync(self,vector,update):
        changed=False;self.last_update=update
        try:
            stat=self.path.stat();stamp=(stat.st_ino,stat.st_size,stat.st_mtime_ns)
            if stamp!=self.stamp:
                self.stamp=stamp
                if stat.st_size>262144:raise ValueError('Live rules exceed 256 KiB')
                plan=normalize(json.loads(self.path.read_text('utf-8-sig')),self.rules)
                if plan['revision']<self.plan['revision'] or plan['revision']==self.plan['revision'] and digest(plan)!=digest(self.plan):
                    raise ValueError('Revision must increase; use publisher for rollback')
                for ops in [plan['permanent'],*plan['temporary']]:
                    if {int(k) for k in ops['card_pool_copies']} & self.banned:raise ValueError('Pool override targets a banned card')
                changed=digest(plan)!=digest(self.plan);self.plan=plan;self.error=None
        except (OSError,ValueError,TypeError) as error:
            message=type(error).__name__+': '+str(error)
            if message!=self.error:self.event('rejected',update=update,error=message)
            self.error=message
        due=self.next_change is not None and update>=self.next_change
        if self.wanted is None or changed or due:
            document,self.next_change=effective(self.plan,update,self.rules)
            if self.wanted is None or document['revision']!=self.wanted['revision']:
                self.active=stage(vector,document);self.wanted=document
                self.event('staged',update=update,document=document,active_counts=dict(Counter(self.active.values())))
        self.write_status()

    def observe(self,episodes):
        for episode in episodes:
            if 'live_rules_next_revision' in episode:
                self.active[str(episode['environment'])]=episode['live_rules_next_revision']
        self.write_status()

    def status(self):
        counts=dict(Counter(self.active.values()))
        wanted=self.wanted or {}
        return dict(plan_revision=self.plan['revision'],desired_revision=wanted.get('revision'),desired=wanted,
            pool_names={k:self.rules.templates[int(k)].name for k in wanted.get('pool_copies',{})},
            active_counts=counts,pending_episodes=sum(n for revision,n in counts.items() if revision!=wanted.get('revision')),
            update=self.last_update,error=self.error,next_schedule_update=self.next_change,
            semantics='staged at update boundary; activated on the next episode; existing episodes retain their edition')

    def write_status(self):atomic(self.run/'live_rules_status.json',self.status())

    def state(self):return dict(plan=self.plan,desired=self.wanted,active=self.active)


def evaluation_config(state):
    config=dict(state['config'])
    if state.get('live_rules'):
        config['live_rules_effective']=state['live_rules']['desired']
    return config
