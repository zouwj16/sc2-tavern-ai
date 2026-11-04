"""Revisioned deadline control for an already initialized distillation session."""
import json
import math
import time
from pathlib import Path

from sc2shop.rl.training_control import normalize
from sc2shop.rl.monitoring import atomic_json


class Deadline:
    def __init__(self, folder, hours, clock=time, *, deadline=None):
        if not math.isfinite(hours) or hours <= 0:
            raise ValueError('Distillation hours must be finite and positive')
        self.folder, self.clock = Path(folder), clock
        self.path = self.folder/'training_control.json'
        plan=self.read()
        self.revision = plan['revision']
        self.learning_rate=plan['parameters'].get('lr')
        self.deadline = clock.time()+hours*3600 if deadline is None else deadline
        self.until = clock.monotonic()+self.deadline-clock.time()
        # A resumed session gets its requested new duration; earlier stop/extend
        # editions belong to the previous session, not this one.
        self.receipt()

    def read(self):
        return normalize(json.loads(self.path.read_text('utf8')) if self.path.exists()
                         else dict(version=1, revision=0, parameters={}))

    def receipt(self):
        atomic_json(self.folder/'training_control_status.json', dict(
            revision=self.revision, applied_revision=self.revision,
            supported=['deadline','lr'], deadline=self.deadline,
            parameters=dict(deadline=self.deadline,**({'lr':self.learning_rate} if self.learning_rate is not None else {})), applied_at=self.clock.time()))

    def active(self):
        plan = self.read()
        if plan['revision'] > self.revision:
            if set(plan['parameters'])-{'deadline','lr'}:
                raise ValueError('Distillation only supports hot deadline and learning-rate control')
            if 'lr' in plan['parameters']:self.learning_rate=plan['parameters']['lr']
            if 'deadline' in plan['parameters']:
                self.deadline = plan['parameters']['deadline']
                self.until = self.clock.monotonic()+self.deadline-self.clock.time()
            self.revision = plan['revision']
            self.receipt()
        return self.clock.monotonic() < self.until
