"""Data-only learner controls, read once per PPO boundary, never per action."""
import copy
import json
import math
import os
from pathlib import Path
import time

from .monitoring import atomic_json, append_json

# Runtimes composed before the learner controls were extended apply only these.
LEGACY_KEYS = ('lr', 'entropy', 'save_every', 'eval_every', 'eval_full_every')
# Learner-side settings that train.py rereads at every PPO boundary. None of
# them reach the sampling workers, so a change never resets environments.
CONFIG_KEYS = ('lr', 'entropy', 'save_every', 'eval_every', 'eval_full_every',
               'clip', 'target_kl', 'epochs', 'minibatch', 'gae_lambda', 'value_coef', 'max_grad_norm',
               'kl_probe_states', 'reference_kl_coef', 'reference_kl_decay_updates', 'reference_kl_decay_seconds',
               'ppg_policy_updates', 'ppg_aux_epochs', 'ppg_clone_coef', 'updates', 'env_steps',
               'storage_budget_bytes', 'storage_reserve_bytes', 'history_interval_seconds', 'history_max_count',
               'evaluation_seconds','checkpoint_seconds','log_seconds')
KEYS = (*CONFIG_KEYS, 'deadline')
VERSION = 1
# key: (integer, lower bound, lower bound allowed, upper bound or None)
LIMITS = dict(
    lr=(False, 0, False, 1), entropy=(False, 0, True, 1),
    save_every=(True, 1, True, None), eval_every=(True, 0, True, None), eval_full_every=(True, 0, True, None),
    clip=(False, 0, False, 1), target_kl=(False, 0, False, None), epochs=(True, 1, True, 100),
    minibatch=(True, 1, True, None), gae_lambda=(False, 0, True, 1), value_coef=(False, 0, True, None),
    max_grad_norm=(False, 0, False, None), kl_probe_states=(True, 0, True, None),
    reference_kl_coef=(False, 0, True, None), reference_kl_decay_updates=(True, 1, True, None),
    reference_kl_decay_seconds=(False, 0, True, None),
    ppg_policy_updates=(True, 1, True, None), ppg_aux_epochs=(True, 1, True, None),
    ppg_clone_coef=(False, 0, True, None), updates=(True, 1, True, None), env_steps=(True, 0, True, None),
    storage_budget_bytes=(True, 0, True, None), storage_reserve_bytes=(True, 0, True, None),
    history_interval_seconds=(False, 0, True, None), history_max_count=(True, 0, True, None),
    evaluation_seconds=(False,1,True,None),checkpoint_seconds=(False,1,True,None),log_seconds=(False,1,True,None),
    deadline=(False, 0, False, None))


def normalize(value):
    if not isinstance(value, dict) or set(value) - {'version', 'revision', 'parameters'}:
        raise ValueError('Expected version, revision, parameters')
    if value.get('version') != VERSION or type(value.get('revision')) is not int or value['revision'] < 0:
        raise ValueError('Invalid training-control version/revision')
    parameters = value.get('parameters')
    if not isinstance(parameters, dict) or set(parameters) - set(KEYS):
        raise ValueError('Unsupported hot training parameter')
    for key, number in parameters.items():
        if type(number) not in (int, float) or not math.isfinite(number):
            raise ValueError('Training controls must be finite numbers')
        integer, low, inclusive, high = LIMITS[key]
        if integer and type(number) is not int:
            raise ValueError('Training control must be an integer: '+key)
        if (number < low if inclusive else number <= low) or (high is not None and number > high):
            raise ValueError('Training control out of range: '+key)
    budget = parameters.get('storage_budget_bytes')
    if budget and parameters.get('storage_reserve_bytes', 0) >= budget:
        raise ValueError('Storage reserve must be smaller than the budget')
    return copy.deepcopy(value)


class PlanReader:
    def __init__(self, run, saved=None):
        self.path = Path(run)/'training_control.json'
        self.plan = normalize(saved or dict(version=VERSION, revision=0, parameters={}))
        self.signature = None
        self.error = None

    def refresh(self):
        """Atomic writers allow one cheap stat on unchanged update boundaries."""
        try:
            stat = self.path.stat()
            signature = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
            if signature == self.signature:return False
            self.signature = signature
            plan = normalize(json.loads(self.path.read_text('utf8')))
            if plan['revision'] < self.plan['revision'] or (plan['revision'] == self.plan['revision'] and plan != self.plan):
                raise ValueError('Training control revision must increase')
            changed = plan != self.plan or self.error is not None
            self.plan, self.error = plan, None
            return changed
        except FileNotFoundError:
            return False  # A missing publication never erases a checkpoint's applied controls.
        except (OSError, ValueError, TypeError) as exc:
            message = str(exc)
            changed = self.error != message
            self.error = message
            return changed  # Preserve the last valid plan; expose the rejected input.


def supported_keys(config, keys=CONFIG_KEYS):
    """Controls that have an effect in this configuration."""
    if not config.get('reference_kl_coef', 0):
        # Without a frozen reference model there is nothing to weight.
        keys = [k for k in keys if not k.startswith('reference_kl_')]
    if config.get('algorithm', 'ppo') != 'ppg':
        keys = [k for k in keys if not k.startswith('ppg_')]
    return tuple(k for k in keys if k in config)


def restore_config(config, checkpoint, keys=LEGACY_KEYS):
    """Resume hot scalars while still checking the immutable runtime baseline.

    A runtime that saved fewer keys never applied the others, so those keep the
    config value here and are applied at the first PPO boundary instead.
    """
    saved = checkpoint.get('training_control') if checkpoint else None
    if not saved:return
    base = {key: config[key] for key in keys}
    if any(saved['base'].get(key, base[key]) != base[key] for key in keys):
        raise ValueError('Hot training-control baseline differs from runtime')
    plan = normalize(saved['plan'])
    expected = dict(base, **{k:v for k,v in plan['parameters'].items() if k in keys and k in saved['base']})
    schedule = saved.get('schedule')
    if schedule:
        from .parameter_schedule import normalize as normalize_schedule
        if normalize_schedule(config.get('parameter_schedules')) != schedule['spec']:
            raise ValueError('Checkpoint schedule differs from runtime')
        if set(schedule.get('values', {})) - set(schedule['spec']):
            raise ValueError('Unknown scheduled value')
        expected.update(schedule.get('values', {}))
    if any(checkpoint['config'].get(key, base[key]) != value for key, value in expected.items()):
        raise ValueError('Checkpoint config differs from applied training controls')
    config.update(expected)


class TrainingControl:
    def __init__(self, run, config, optimizer, checkpoint=None, keys=LEGACY_KEYS, on_change=None):
        self.run, self.config, self.optimizer = Path(run), config, optimizer
        self.keys, self.on_change = tuple(keys), on_change
        saved = (checkpoint or {}).get('training_control')
        # After restore_config, config holds applied values; the baseline is the saved one.
        self.base = {k: saved['base'].get(k, config[k]) if saved else config[k] for k in self.keys}
        self.reader = PlanReader(run, saved['plan'] if saved else None)
        self.accepted = copy.deepcopy(self.reader.plan)  # what checkpoints record as applied
        supervisor = self.run/'supervisor.json'
        self.deadline = (json.loads(supervisor.read_text('utf8')).get('deadline') if supervisor.exists()
                         else time.time()+config['hours']*3600 if config['hours'] else None)
        self.applied = None
        from .parameter_schedule import ParameterSchedule
        origin = self.deadline-config['hours']*3600 if self.deadline and config['hours'] else time.time()
        self.schedule = ParameterSchedule(config, origin, saved.get('schedule') if saved else None)

    def keep_running(self, update):
        self.reader.refresh()
        plan = self.reader.plan
        if self.applied != (plan, self.reader.error):
            parameters = plan['parameters']
            unsupported = sorted(set(parameters) - set(self.keys) - {'deadline'})
            error = self.reader.error or ('Not applied by this runtime: '+', '.join(unsupported) if unsupported else None)
            candidate = {key: parameters.get(key, self.base[key]) for key in self.keys}
            try:
                if self.on_change:self.on_change(dict(self.config, **candidate))
                self.accepted = copy.deepcopy(plan)
            except ValueError as exc:
                # Keep the previously applied learner values (the supervisor
                # applies the deadline on its own); the receipt shows why.
                error, candidate = str(exc), {k: self.config[k] for k in self.keys}
            self.config.update(candidate)
            for group in self.optimizer.param_groups:group['lr'] = self.config['lr']
            if 'deadline' in parameters:self.deadline = parameters['deadline']
            record = dict(version=VERSION, revision=plan['revision'], update=update, pid=os.getpid(),
                          parameters={**{k:self.config[k] for k in self.keys}, 'deadline':self.deadline},
                          supported=[*self.keys, 'deadline'],
                          error=error, applied_at=time.time(), boundary='before next rollout')
            atomic_json(self.run/'training_control_status.json', record)
            append_json(self.run/'training_control_events.jsonl', record)
            self.applied = (copy.deepcopy(plan), self.reader.error)
        if self.schedule.spec:
            now = time.time()
            self.schedule.apply(self.config, self.optimizer, now, self.accepted['parameters'])
            record = dict(revision=self.accepted['revision'], update=update, applied_at=now,
                          parameters={**{k:self.config[k] for k in self.keys}, 'deadline':self.deadline},
                          schedule=self.schedule.state(), supported=[*self.keys, 'deadline'],
                          error=self.reader.error, boundary='before next rollout', pid=os.getpid())
            atomic_json(self.run/'training_control_status.json', record)
        return self.deadline is None or time.time() < self.deadline

    def state(self):
        result = dict(base=copy.deepcopy(self.base), plan=copy.deepcopy(self.accepted))
        if self.schedule.spec: result['schedule'] = self.schedule.state()
        return result


class DeadlineControl:
    """The supervisor and learner read the same absolute deadline publication."""
    def __init__(self, run):
        self.run, self.reader = Path(run), PlanReader(run)
        self.applied = None

    def refresh(self, deadline):
        self.reader.refresh()
        plan = self.reader.plan
        deadline = plan['parameters'].get('deadline', deadline)
        marker = (plan, self.reader.error, deadline)
        if self.applied != marker:
            atomic_json(self.run/'training_control_supervisor.json', dict(
                revision=plan['revision'], deadline=deadline, error=self.reader.error,
                pid=os.getpid(), applied_at=time.time()))
            self.applied = (copy.deepcopy(plan), self.reader.error, deadline)
        return deadline
