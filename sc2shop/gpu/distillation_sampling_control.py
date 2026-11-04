"""Revisioned specialist replay weights, independent of model and environment controls."""
import json
import math
import time
from pathlib import Path

from sc2shop.rl.monitoring import atomic_json, append_json


def normalize(plan):
    if not isinstance(plan, dict) or set(plan) not in ({'version', 'revision', 'specialist_multiplier'}, {'version', 'revision', 'specialist_multiplier', 'hero_multipliers'}):
        raise ValueError('Expected version, revision, specialist_multiplier')
    if type(plan['version']) is not int or plan['version'] != 1 or type(plan['revision']) is not int or plan['revision'] < 0:
        raise ValueError('Invalid sampling control version/revision')
    multiplier = plan['specialist_multiplier']
    if type(multiplier) not in (int, float) or not math.isfinite(multiplier) or multiplier <= 0:
        raise ValueError('specialist_multiplier must be a finite positive number')
    overrides = plan.get('hero_multipliers', {})
    if not isinstance(overrides, dict):raise ValueError('hero_multipliers must be a mapping')
    for hero, value in overrides.items():
        if (not isinstance(hero, str) or not hero.isdecimal() or str(int(hero)) != hero or int(hero) <= 0
                or type(value) not in (int, float) or not math.isfinite(value) or value <= 0):
            raise ValueError('Hero multipliers require positive hero IDs and finite positive weights')
    return dict(plan, **({'hero_multipliers': dict(overrides)} if 'hero_multipliers' in plan else {}))


class SamplingControl:
    def __init__(self, folder, replay, specialists, saved=None):
        self.folder = Path(folder)
        self.path = self.folder/'sampling_control.json'
        self.replay = replay
        self.specialists = dict(specialists)
        self.supported = hasattr(replay, 'specialist_multiplier') and bool(specialists)
        self.plan = normalize(saved or dict(version=1, revision=0, specialist_multiplier=1.))
        self.signature = None
        self.error = None
        self.apply()
        self.sync(0, force=True)

    def validate(self, plan):
        overrides = plan.get('hero_multipliers', {})
        if not set(map(int, overrides)).issubset(self.specialists):
            raise ValueError('Hero multiplier must target a configured specialist')
        if overrides and not hasattr(self.replay, 'hero_multipliers'):
            raise ValueError('This replay does not support individual hero weights')

    def apply(self):
        self.validate(self.plan)
        if self.plan['specialist_multiplier'] != 1 and not self.supported:
            raise ValueError('Specialist sampling requires unbalanced device replay and specialist teachers')
        if self.supported:
            self.replay.specialist_ids = tuple(self.specialists)
            self.replay.specialist_multiplier = self.plan['specialist_multiplier']
            self.replay.hero_multipliers = {int(k): v for k, v in self.plan.get('hero_multipliers', {}).items()}

    def sync(self, update, force=False):
        changed = force
        try:
            if self.path.exists():
                stat = self.path.stat()
                signature = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
                if signature != self.signature:
                    self.signature = signature
                    plan = normalize(json.loads(self.path.read_text('utf8')))
                    if plan['revision'] < self.plan['revision'] or (plan['revision'] == self.plan['revision'] and plan != self.plan):
                        raise ValueError('Sampling control revision must increase')
                    if plan['specialist_multiplier'] != 1 and not self.supported:
                        raise ValueError('This replay does not support specialist weights')
                    self.validate(plan)
                    self.plan, self.error = plan, None
                    self.apply()
                    changed = True
        except (OSError, ValueError, TypeError) as exc:
            self.error = str(exc)
            changed = True
        if changed:
            receipt = dict(supported=['specialist_multiplier', 'hero_multipliers'] if self.supported else [],
                applied_revision=self.plan['revision'], plan=self.plan, specialists=self.specialists,
                update=update, applied_at=time.time(), error=self.error)
            atomic_json(self.folder/'sampling_control_status.json', receipt)
            append_json(self.folder/'sampling_control_events.jsonl', receipt)


def weighted_take(buffer, count, multiplier, specialist_ids, hero_multipliers=None):
    """Weighted draws without replacement; ordinary rows have relative weight one."""
    import torch
    if count > len(buffer):
        raise ValueError('Batch exceeds replay; do not silently repeat samples')
    if not count:
        return tuple(x[:0] for x in buffer.data), 0, 0
    heroes = torch.expm1(buffer.data[0][:, 1].float()*5).round().long()
    special = torch.isin(heroes, torch.tensor(specialist_ids, device=heroes.device))
    hero_multipliers = hero_multipliers or {}
    if multiplier == 1 and all(v == 1 for v in hero_multipliers.values()):
        indices = torch.randperm(len(buffer), device=heroes.device)[:count]
    else:
        # Absolute per-hero overrides remain relative to ordinary rows (1).
        scale = max(1., multiplier, *hero_multipliers.values())
        weights = torch.where(special,
            torch.tensor(multiplier/scale, dtype=torch.float64, device=heroes.device),
            torch.tensor(1./scale, dtype=torch.float64, device=heroes.device))
        for hero, value in hero_multipliers.items():
            weights = torch.where(heroes == int(hero), value/scale, weights)
        indices = torch.multinomial(weights, count, replacement=False)
    return tuple(x[indices] for x in buffer.data), int(special[indices].sum()), int(special.sum())
