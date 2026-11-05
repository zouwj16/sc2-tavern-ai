"""Run registration: one ``run.json`` per run directory.

A run's directory name follows ``<target>-<purpose>-<YYYYMMDD>[-<n>]``::

    target   race-p | race-z | race-t | race-n | hero-<name> | student | mixed
    purpose  rl | finetune | specialist | distill | eval

``run.json`` is what the training dashboard discovers and titles runs by, so
every entry point that creates a run (``scripts/start.py``,
``scripts/continue.py``, distillation, evaluations) calls ``register``.
Hyperparameters stay out of the name; ``display.detail`` carries the short
qualifier shown next to the generated title.
"""
import json
import os
from pathlib import Path
import re
import time

FORMAT_VERSION = 1
KINDS = ('ppo', 'distill', 'eval')
PURPOSES = dict(rl='强化学习', finetune='微调', specialist='专项', distill='蒸馏', eval='评估')
TARGETS = {'race-p': 'P 倾向', 'race-z': 'Z 倾向', 'race-t': 'T 倾向', 'race-n': 'N 倾向', 'student': '学生', 'mixed': '混合'}
NAME = re.compile(r'(?P<target>race-[pztn]|student|mixed|hero-[a-z0-9]+(?:-[a-z0-9]+)*?)'
                  r'-(?P<purpose>%s)-(?P<date>20\d{6})(?:-(?P<index>[1-9]\d*))?' % '|'.join(PURPOSES))
FILE = 'run.json'


def parse(name):
    """Split a run name into its parts, or raise with the naming rule."""
    match = NAME.fullmatch(name)
    if not match:
        raise ValueError('Run name %r does not follow <target>-<purpose>-<YYYYMMDD>[-<n>]; target is '
                         'race-p|race-z|race-t|race-n|hero-<name>|student|mixed and purpose is %s'
                         % (name, '|'.join(PURPOSES)))
    parts = match.groupdict()
    time.strptime(parts['date'], '%Y%m%d')
    return parts


def title(record, hero=None):
    """Dashboard title generated from the record, never typed by hand."""
    display = record.get('display') or {}
    if record.get('legacy'):
        return display['title']
    parts = parse(record['name'])
    hero_name = hero if parts['target'].startswith('hero-') else None
    target = hero_name or display.get('target') or TARGETS.get(parts['target']) or parts['target'][len('hero-'):]
    words = [target, display.get('purpose') or PURPOSES[parts['purpose']]]
    if display.get('detail'):
        words.append(display['detail'])
    words.append(parts['date'][4:6] + '-' + parts['date'][6:] + ('#' + parts['index'] if parts['index'] else ''))
    return ' · '.join(words)


def validate(record, name=None):
    if record.get('format_version') != FORMAT_VERSION:
        raise ValueError('Unsupported run.json format')
    if record.get('kind') not in KINDS:
        raise ValueError('run.json kind must be one of ' + ', '.join(KINDS))
    if name is not None and record.get('name') != name:
        raise ValueError('run.json name %r differs from its directory %r' % (record.get('name'), name))
    display = record.get('display') or {}
    if not set(display) <= {'target', 'purpose', 'detail', 'title'}:
        raise ValueError('Unknown display fields: ' + ', '.join(sorted(set(display)-{'target', 'purpose', 'detail', 'title'})))
    if record.get('legacy'):
        if not display.get('title'):
            raise ValueError('A legacy run.json needs display.title')
    else:
        if 'title' in display:
            raise ValueError('display.title is only for legacy runs; titles are generated from the name')
        parse(record['name'])
    budget = record.get('budget') or {}
    if not set(budget) <= {'env_steps', 'hours'} or any(not isinstance(v, (int, float)) or v < 0 for v in budget.values()):
        raise ValueError('budget holds non-negative env_steps and hours only')
    return record


def load(run):
    """The run's validated record, or None when it was never registered."""
    path = Path(run)/FILE
    if not path.exists():
        return None
    return validate(json.loads(path.read_text('utf8')), Path(run).name)


def _write(path, record):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(temporary, path)


def update_display(run, **display):
    """Update labels while preserving identity, clocks and continuation metadata."""
    run = Path(run)
    record = load(run)
    record['display'] = dict(record['display'], **display)
    validate(record, run.name)
    _write(run/FILE, record)
    return record


def register(run, kind, task=None, parent=None, display=None, deadline=None, budget=None, started=None):
    """Write ``run.json`` for a new run; an existing record must agree on identity.

    Resuming the same run keeps its record. ``parent`` names the run this one
    continues (same storage root), so the dashboard draws one curve.
    """
    run = Path(run)
    record = dict(format_version=FORMAT_VERSION, kind=kind, name=run.name, display=dict(display or {}),
                  task=None if task is None else str(task), parent=parent,
                  started=time.time() if started is None else started, deadline=deadline,
                  budget=dict(budget or {}))
    validate(record, run.name)
    existing = load(run)
    if existing is not None:
        for key in ('kind', 'name', 'parent'):
            if existing.get(key) != record[key]:
                raise ValueError('run.json %s is %r, not %r' % (key, existing.get(key), record[key]))
        return existing
    run.mkdir(parents=True, exist_ok=True)
    _write(run/FILE, record)
    return record


def backfill(run, kind, title, parent=None, started=None):
    """Record a run created before registration existed; never overwrites."""
    run = Path(run)
    if (run/FILE).exists():
        return load(run)
    record = validate(dict(format_version=FORMAT_VERSION, kind=kind, name=run.name, legacy=True,
                           display=dict(title=title), task=None, parent=parent, started=started,
                           deadline=None, budget={}), run.name)
    _write(run/FILE, record)
    return record
