"""Crash-safe run telemetry; dashboard consumes files, never training objects."""
import json
from collections import deque
import os
from pathlib import Path
import time

import numpy as np


def clean(value):
    if isinstance(value, dict): return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean(v) for v in value]
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, (float, np.floating)): return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer): return int(value)
    return value


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
    temp.write_text(json.dumps(clean(value), ensure_ascii=False, allow_nan=False), encoding='utf8')
    # Windows readers can briefly deny replacement of an open destination.
    # Retry the same complete temp file; never fall back to a torn write.
    for attempt in range(10):
        try:
            os.replace(temp, path)
            break
        except PermissionError:
            if attempt == 9: raise
            time.sleep(min(.02 * 2**attempt, .2))


def append_json(path, value):
    with Path(path).open('a', encoding='utf8') as f:
        f.write(json.dumps(clean(value), ensure_ascii=False, allow_nan=False)+'\n')


class Monitor:
    def __init__(self, run, enabled=True, compact_training_logs=False):
        self.run = Path(run); self.run.mkdir(parents=True, exist_ok=True)
        self.started = time.time(); self.last_write = 0.; self.state = {}
        self.progress = deque()
        self.compact_training_logs = compact_training_logs
        self.writer = None
        if enabled:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.writer = SummaryWriter(str(self.run/'tensorboard'), flush_secs=10)
            except ImportError: pass

    def status(self, phase=None, force=False, **fields):
        now = time.time()
        changed = phase is not None and phase != self.state.get('phase')
        self.state.update(fields)
        if phase:
            self.state['phase'] = phase
        if changed:
            self.state['phase_started_at'] = now
            self.progress.clear()
            self.progress.append((now, 0))
        current = self.state.get('phase')
        counter, rate = ({'sampling': ('samples_done', 'sampling_samples_per_second'),
                          'optimizing': ('optimizer_samples_done', 'optimizer_samples_per_second')}
                         .get(current, (None, None)))
        if counter in fields:
            self.progress.append((now, fields[counter]))
            while len(self.progress) > 2 and self.progress[1][0] < now - 2:
                self.progress.popleft()
            start, count = self.progress[0]
            self.state[rate] = ((fields[counter]-count)/(now-start) if now > start else None)
        if force or changed or now-self.last_write >= .5:
            self.state.update(pid=os.getpid(), heartbeat=now, session_started=self.started,
                              elapsed_s=now-self.started)
            atomic_json(self.run/'status.json', self.state)
            self.last_write = now

    def scalars(self, prefix, values, step):
        if not self.writer: return
        for name, value in values.items():
            if isinstance(value, (float, int, np.number)) and np.isfinite(value):
                self.writer.add_scalar(prefix+'/'+name, value, step)

    def training(self, summary):
        self.state.update(overall_samples_per_second=summary['samples_per_second'],
                          last_update_seconds=summary.get('update_seconds'),
                          last_sampling_samples_per_second=summary.get('sampling_samples_per_second'),
                          last_optimizer_samples_per_second=summary.get('optimizer_samples_per_second'))
        record = summary
        if self.compact_training_logs:
            record = {k:v for k,v in summary.items() if k != 'episodes'}
            episodes = summary.get('episodes', [])
            record['episode_count'] = len(episodes)
            if episodes:
                record['episode_objective_mean'] = float(np.mean([e['objective'] for e in episodes]))
                record['episode_length_mean'] = float(np.mean([e['steps'] for e in episodes]))
        append_json(self.run/'metrics.jsonl', record)
        self.scalars('train', {k:v for k,v in summary.items() if k != 'steps'}, summary['steps'])
        self.scalars('action_fraction', summary.get('action_fraction', {}), summary['steps'])
        episodes = summary.get('episodes', [])
        if episodes:
            self.scalars('train_episode', {'objective': np.mean([e['objective'] for e in episodes]),
                         'length': np.mean([e['steps'] for e in episodes])}, summary['steps'])
        if self.writer: self.writer.flush()

    def evaluation(self, result):
        append_json(self.run/'evaluations.jsonl', result)
        self.scalars('validation/'+result['suite'], result['statistics'], result['steps'])
        self.scalars('validation_round/'+result['suite'], {str(t):r['mean'] for t,r in result['rounds'].items()}, result['steps'])
        for name, paired in result['comparisons'].items():
            self.scalars('validation_paired/'+result['suite']+'/'+name, paired, result['steps'])
        if self.writer: self.writer.flush()

    def close(self):
        if self.writer: self.writer.close()


def diagnostics(values, returns, advantages, actions, storage, action_schema):
    v, y, a = np.asarray(values).reshape(-1), np.asarray(returns).reshape(-1), np.asarray(advantages).reshape(-1)
    variance = float(np.var(y))
    kinds = [item['kind'] for item in action_schema]
    counts = {}
    for index in np.asarray(actions).reshape(-1): counts[kinds[index]] = counts.get(kinds[index], 0)+1
    legal_counts = np.asarray([np.count_nonzero(o['mask']) for o in storage])
    return dict(explained_variance=1-float(np.var(y-v))/variance if variance > 1e-12 else None,
                value_rmse=float(np.sqrt(np.mean((y-v)**2))), value_mean=float(v.mean()),
                return_mean=float(y.mean()), return_std=float(y.std()),
                advantage_mean=float(a.mean()), advantage_std=float(a.std()),
                legal_actions_mean=float(legal_counts.mean()), legal_actions_min=int(legal_counts.min()),
                action_fraction={k:c/len(a) for k,c in sorted(counts.items())})
