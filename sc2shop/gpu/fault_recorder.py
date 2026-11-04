"""CPU evidence survives a poisoned CUDA context; never diagnoses from a late API error."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import time
import traceback

from sc2shop.rl.monitoring import atomic_json


class FaultRecorder:
    def __init__(self, folder, mode='boundary', *, identity=None):
        if mode not in ('metadata','boundary','sync'):
            raise ValueError('fault_capture must be metadata, boundary or sync')
        self.mode=mode
        self.folder=Path(folder)/'cuda_faults'
        self.folder.mkdir(parents=True,exist_ok=True)
        self.identity=dict(identity or {},pid=os.getpid(),mode=mode)
        self.operation_name='initialization';self.context={};self.confirmed=None
        self.buffers=[{},{}];self.boundary=None;self.slot=0
        self.actions=None;self.action_count=0;self.order=None
        self.scalars={};self.timings={}

    def event(self, name, **values):
        row=dict(time=time.time(),event=name,**values)
        path=self.folder/'events.jsonl'
        if path.exists() and path.stat().st_size>8*1024**2:
            path.replace(self.folder/'events.previous.jsonl')
        with path.open('a',encoding='utf8') as log:log.write(json.dumps(row,ensure_ascii=False)+'\n')

    def begin(self, update, **scalars):
        self.context=dict(update=update);self.scalars=dict(scalars)
        self.action_count=0;self.order=None;self.timings={}
        self.event('update',update=update,scalars=self.scalars)

    @contextmanager
    def operation(self, name, **context):
        self.operation_name=name;self.context.update(context)
        yield
        if self.mode=='sync':
            import torch
            torch.cuda.synchronize()
            self.confirm(name)

    def confirm(self, name):
        # Call only after an existing synchronization, or the sync-mode barrier.
        self.confirmed=dict(operation=name,**self.context)

    def capture(self, checkpoint):
        if self.mode=='metadata':return
        from .checkpoint_writer import _cpu_snapshot
        started=time.perf_counter()
        # Publish only after every transfer succeeds. A partially copied next
        # slot cannot destroy the previous good CPU boundary.
        snapshot=_cpu_snapshot(checkpoint,self.buffers[self.slot])
        self.boundary=snapshot;self.slot=1-self.slot
        self.timings['boundary_copy_seconds']=time.perf_counter()-started
        self.confirm('boundary_snapshot')

    def record_action(self, action, step, horizon):
        if self.mode!='sync':return
        import torch
        shape=(horizon,*action.shape)
        if self.actions is None or self.actions.shape!=shape:
            self.actions=torch.empty(shape,dtype=action.dtype,device='cpu',pin_memory=action.is_cuda)
        # Debug mode deliberately completes this copy before env.advance.
        self.actions[step].copy_(action)
        self.action_count=step+1

    def record_rollout(self, actions):
        if self.mode!='boundary':return
        import torch
        if self.actions is None or self.actions.shape!=actions.shape:
            self.actions=torch.empty_like(actions,device='cpu',pin_memory=actions.is_cuda)
        self.actions.copy_(actions);self.action_count=len(actions)

    def record_order(self, order):
        if self.mode!='metadata':self.order=order.detach().cpu().clone()

    def learning(self, **scalars):
        self.scalars.update(scalars)
        self.event('learning',**self.context,scalars=self.scalars)

    def fail(self, error):
        """Only CPU objects/file operations here, including after illegal-address errors."""
        from .checkpoint_writer import write
        incident=self.folder/f'incident-{time.time_ns()}-{os.getpid()}'
        incident.mkdir()
        report=dict(self.identity,operation=self.operation_name,context=dict(self.context),
            last_synchronized=self.confirmed,scalars=self.scalars,timings=self.timings,
            error=str(error),traceback=''.join(traceback.format_exception(type(error),error,error.__traceback__)),
            root_cause='unconfirmed',synchronization_enabled=self.mode=='sync',
            boundary_update=self.boundary.get('updates') if self.boundary is not None else None,
            action_prefix=self.action_count,checkpoint=None)
        if self.boundary is not None:
            try:
                payload=dict(self.boundary,fault_replay=dict(
                    actions=self.actions[:self.action_count] if self.actions is not None else None,
                    optimizer_order=self.order,scalars=self.scalars,context=dict(self.context)))
                write(incident/'boundary.pt',payload)
                report['checkpoint']=str(incident/'boundary.pt')
            except Exception as save_error:report['capture_error']=str(save_error)
        atomic_json(incident/'failure.json',report)
        atomic_json(self.folder/'latest.json',report)
        # Only our incident directories are eligible; ordinary checkpoints and
        # the auto-recovery attempt history are never part of this retention.
        incidents=sorted(self.folder.glob('incident-*'))
        for old in incidents[:-4]:
            if old.is_dir() and old.resolve().parent==self.folder.resolve():shutil.rmtree(old)
        return report

    def close(self):
        self.boundary=None;self.buffers=[{},{}];self.actions=None;self.order=None
