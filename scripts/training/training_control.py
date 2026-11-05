"""Publish and inspect supported hot learner settings for one CUDA PPO run."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sc2shop.rl.training_control import CONFIG_KEYS, LEGACY_KEYS, LIMITS, normalize
from sc2shop.rl.monitoring import atomic_json


def read(path):return json.loads(path.read_text('utf8'))


def parameter_patch(value):
    if not isinstance(value,dict):raise ValueError('Input must be an object of parameter updates')
    if 'parameters' in value or 'version' in value:
        return normalize(value)['parameters']
    return normalize(dict(version=1,revision=0,parameters=value))['parameters']


def check_supported(run, patch):
    """The learner receipt lists the keys its runtime applies; older receipts predate the list."""
    if patch.get('reference_kl_coef', 0):
        from sc2shop.rl.reference_policy import run_profile, validate
        validate(dict(run_profile(run), reference_kl_coef=patch['reference_kl_coef']))
    receipt = Path(run)/'training_control_status.json'
    supported = (read(receipt).get('supported') if receipt.exists() else None) or [*LEGACY_KEYS, 'deadline']
    if set(patch) - set(supported):
        raise ValueError('Not supported by this runtime: '+', '.join(sorted(set(patch)-set(supported))))


def publish(run, patch, *, expected_revision=None, extend_hours=None, validate_only=False):
    """One revisioned publisher for CLI controls and learner budget activation."""
    run = Path(run); control = run/'training_control.json'
    check_supported(run, patch)
    with (run/'training_control_publish.lock').open('a+b') as lock:
        if os.name=='nt':
            import msvcrt
            lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_LOCK,1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        old = normalize(read(control) if control.exists() else dict(version=1, revision=0, parameters={}))
        if expected_revision is not None and old['revision'] != expected_revision:
            raise ValueError('Training control changed since the requested revision')
        patch = dict(patch)
        if extend_hours is not None:
            learner = read(run/'status.json')
            previous = max(old['parameters'].get('deadline', 0), learner['deadline'])
            patch['deadline'] = previous+extend_hours*3600
        new = copy.deepcopy(old); new['revision'] += 1; new['parameters'].update(patch)
        new = normalize(new)
        if 'deadline' in patch and patch['deadline'] <= time.time():
            raise ValueError('Publish a future deadline; use continue.py stop to stop now')
        if not validate_only:
            archive = run/'training_control_editions'; archive.mkdir(exist_ok=True)
            atomic_json(archive/(str(new['revision'])+'.json'), dict(plan=new, previous=old, published_at=time.time()))
            atomic_json(control, new)
    return new


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--status', action='store_true')
    p.add_argument('--input', type=Path, help='JSON object of parameter updates; omitted keys keep their current overrides')
    p.add_argument('--deadline', type=float)
    p.add_argument('--extend-hours', type=float)
    p.add_argument('--expected-revision', type=int)
    p.add_argument('--validate-only', action='store_true')
    for key in CONFIG_KEYS:p.add_argument('--'+key.replace('_','-'), type=int if LIMITS[key][0] else float)
    args = p.parse_args()
    run = args.run.resolve()
    learner = read(run/'status.json')
    seal = read(Path(read(run/'launch.json')['runtime'])/'RUNTIME.json')
    if 'sc2shop/rl/training_control.py' not in seal['files']:
        raise ValueError('This runtime predates hot training control')
    control = run/'training_control.json'
    if args.status:
        print(json.dumps(dict(plan=read(control) if control.exists() else None,
            learner=read(run/'training_control_status.json') if (run/'training_control_status.json').exists() else None), indent=2))
        return
    patch = parameter_patch(read(args.input)) if args.input else {}
    patch.update({key:getattr(args,key) for key in (*CONFIG_KEYS,'deadline') if getattr(args,key) is not None})
    if args.extend_hours is not None:
        if 'deadline' in patch or not 0 < args.extend_hours < float('inf'):
            raise ValueError('Choose a positive extension or an absolute deadline')
    if not patch and args.extend_hours is None:raise ValueError('No parameter updates supplied')
    check_supported(run, patch)
    new = publish(run, patch, expected_revision=args.expected_revision, extend_hours=args.extend_hours,
                  validate_only=args.validate_only)
    print(json.dumps(dict(passed=True, published=not args.validate_only, run=str(run), plan=new,
                          activation='next PPO update boundary'), indent=2))


if __name__=='__main__':main()
