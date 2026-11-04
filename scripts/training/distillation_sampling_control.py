"""Publish specialist replay weight multipliers to a supported distillation run."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sc2shop.gpu.distillation_sampling_control import normalize
from sc2shop.rl.monitoring import atomic_json


def publish(run, multiplier=None, expected_revision=None, *, hero_multipliers=None, clear_hero_multipliers=False):
    run=Path(run)
    receipt=json.loads((run/'sampling_control_status.json').read_text('utf8'))
    if 'specialist_multiplier' not in receipt['supported']:
        raise ValueError('This runtime does not support specialist sampling control')
    if hero_multipliers is not None and 'hero_multipliers' not in receipt['supported']:
        raise ValueError('This runtime does not support individual hero weights')
    with (run/'sampling_control_publish.lock').open('a+b') as lock:
        if os.name=='nt':
            import msvcrt
            lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_LOCK,1)
        else:
            import fcntl
            fcntl.flock(lock,fcntl.LOCK_EX)
        path=run/'sampling_control.json'
        old=normalize(json.loads(path.read_text('utf8')) if path.exists() else receipt['plan'])
        if expected_revision is not None and expected_revision!=old['revision']:
            raise ValueError('Sampling control changed since the requested revision')
        plan=dict(version=1,revision=old['revision']+1,
                  specialist_multiplier=old['specialist_multiplier'] if multiplier is None else multiplier)
        overrides={} if clear_hero_multipliers else dict(old.get('hero_multipliers', {}))
        if hero_multipliers is not None:overrides.update(hero_multipliers)
        if overrides:
            if not set(overrides).issubset(receipt['specialists']):
                raise ValueError('Hero multiplier must target a configured specialist')
            plan['hero_multipliers']=overrides
        plan=normalize(plan)
        archive=run/'sampling_control_editions';archive.mkdir(exist_ok=True)
        atomic_json(archive/(str(plan['revision'])+'.json'),dict(previous=old,plan=plan,published_at=time.time()))
        atomic_json(path,plan)
        return plan


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path)
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--multiplier',type=float,help='Specialist row weight relative to ordinary rows (default 1)')
    modes.add_argument('--hero-multiplier',nargs='+',metavar='HERO=WEIGHT',help='Absolute replay weight for specialist ID or exact hero name')
    modes.add_argument('--natural',action='store_true',help='Restore uniform replay draws')
    modes.add_argument('--status',action='store_true')
    parser.add_argument('--expected-revision',type=int)
    args=parser.parse_args()
    if args.status:
        result=json.loads((args.run/'sampling_control_status.json').read_text('utf8'))
        path=args.run/'sampling_control.json'
        result['published_plan']=json.loads(path.read_text('utf8')) if path.exists() else None
    else:
        overrides=None
        if args.hero_multiplier:
            receipt=json.loads((args.run/'sampling_control_status.json').read_text('utf8'))
            names={v:k for k,v in receipt['specialists'].items()}
            overrides={}
            for item in args.hero_multiplier:
                hero,sep,value=item.partition('=')
                if not sep:parser.error('Use HERO=WEIGHT')
                hero=names.get(hero,hero)
                if hero in overrides:parser.error('Duplicate hero multiplier')
                overrides[hero]=float(value)
        result=dict(published=publish(args.run,1. if args.natural else args.multiplier,args.expected_revision,
                    hero_multipliers=overrides,clear_hero_multipliers=args.natural),
                    note='Published; inspect --status for applied_revision and error')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
