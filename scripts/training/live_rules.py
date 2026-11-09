"""Validate, publish, clear or roll back data-only live rules for one live run."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    action=p.add_mutually_exclusive_group(required=True)
    action.add_argument('--input',type=Path);action.add_argument('--clear',action='store_true')
    action.add_argument('--rollback',action='store_true');action.add_argument('--status',action='store_true')
    action.add_argument('--clear-temporary',action='store_true')
    action.add_argument('--remove-temporary',metavar='ID')
    action.add_argument('--scale-first-seven', type=float, metavar='FACTOR')
    action.add_argument('--set-pool', metavar='CARD=COPIES')
    action.add_argument('--ban-sales', metavar='ID,ID', help='Replace training sale-ban list; use none to clear')
    p.add_argument('--expected-revision', type=int)
    p.add_argument('--evaluation',action='store_true',help='Publish separate permanent evaluation scoring at event boundaries')
    p.add_argument('--validate-only',action='store_true');args=p.parse_args();run=args.run.resolve()
    def read(path):return json.loads(path.read_text('utf-8-sig'))
    launch=read(run/'launch.json');runtime=Path(launch['runtime']);config=read(run/'config.json')
    if not config.get('live_rules_file'):raise ValueError('This run needs the one-time live-rule runtime migration')
    if args.status:
        print(json.dumps(read(run/('evaluation_rules_status.json' if args.evaluation else 'live_rules_status.json')),ensure_ascii=False,indent=2));return
    from scripts.training.verified_runtime import select_runtime
    select_runtime(runtime)
    from sc2shop.native.rules import load_rules
    from sc2shop.native.live_rules import normalize,empty_plan,digest
    from sc2shop.rl.live_rules import atomic
    path=run/'evaluation_rules.json' if args.evaluation else Path(config['live_rules_file']);path=path if path.is_absolute() else run/path
    if path.resolve().parent!=run:raise ValueError('Live control file must belong to the selected run')
    with (run/('evaluation_rules_publish.lock' if args.evaluation else 'live_rules_publish.lock')).open('a+b') as lock:
        if os.name=='nt':
            import msvcrt
            lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_LOCK,1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        rules=load_rules();old=normalize(read(path) if path.exists() else empty_plan(),rules)
        if args.expected_revision is not None and old['revision'] != args.expected_revision:
            raise ValueError('Live rules changed; re-read before publishing')
        archive=run/('evaluation_rules_editions' if args.evaluation else 'live_rules_editions')
        scaled = None
        if args.ban_sales is not None:
            new=copy.deepcopy(old)
            new['permanent']['banned_card_sales']=[] if args.ban_sales=='none' else [int(v) for v in args.ban_sales.split(',')]
        elif args.set_pool is not None:
            identity,copies=args.set_pool.split('=',1)
            if any(identity in layer['card_pool_copies'] for layer in old['temporary']):
                raise ValueError('Target card has a temporary override')
            new=copy.deepcopy(old)
            new['permanent']['card_pool_copies'][identity]=int(copies)
        elif args.scale_first_seven is not None:
            import math
            factor = args.scale_first_seven
            if not math.isfinite(factor) or factor <= 0:
                raise ValueError('Round-weight scale must be finite and positive')
            if any(layer['round_score_weights'] is not None for layer in old['temporary']):
                raise ValueError('Temporary round weights require an explicit layered adjustment')
            weights = old['permanent']['round_score_weights']
            if weights is None:
                weights = config['round_score_weights']
            from sc2shop.rounds import score_weights
            weights = score_weights(weights)
            new = copy.deepcopy(old)
            new['permanent']['round_score_weights'] = [value*factor if i < 7 else value for i,value in enumerate(weights)]
            scaled = dict(factor=factor, before=weights, after=new['permanent']['round_score_weights'], previous_plan=old)
        elif args.remove_temporary:
            new=dict(old,temporary=[layer for layer in old['temporary'] if layer['id']!=args.remove_temporary])
        elif args.clear_temporary:new=dict(old,temporary=[])
        elif args.clear:new=empty_plan()
        elif args.rollback:
            candidates=sorted(archive.glob('*.json'))
            previous=[f for f in candidates if int(f.name.split('-')[0])<old['revision']]
            if not previous:raise ValueError('No previous live-rule edition to restore')
            new=read(previous[-1])
        else:
            if args.input.stat().st_size>262144:raise ValueError('Live rules exceed 256 KiB')
            new=read(args.input)
        new=copy.deepcopy(new);new['revision']=old['revision']+1;new=normalize(new,rules)
        if new['permanent'].get('banned_card_sales') and (args.evaluation or config.get('backend')!='cuda-jax-ppo'):
            raise ValueError('Sale bans require the CUDA PPO training runtime; formal evaluation remains unrestricted')
        if args.evaluation:
            if new['temporary'] or new['permanent'].get('card_pool_copies') or new['permanent'].get('hero_probabilities'):
                raise ValueError('Evaluation scoring uses permanent values and the formal pool; no training-step schedules or hero sampling overrides')
        if config.get('backend')=='cuda-jax-ppo':
            from sc2shop.gpu.live_control import supported_plan
            supported_plan(new)
        banned=set(config.get('banned_cards') or [])
        for layer in [new['permanent'],*new['temporary']]:
            if {int(k) for k in layer['card_pool_copies']} & banned:raise ValueError('Pool override targets a banned card')
        if not args.validate_only:
            archive.mkdir(exist_ok=True)
            for edition in (old,new):
                file=archive/(f"{edition['revision']:012d}-"+digest(edition)+'.json')
                if not file.exists():atomic(file,edition)
            atomic(path,new)
        report=dict(passed=True,published=not args.validate_only,revision=new['revision'],sha256=digest(new),
            control=str(path),activation='next evaluation event' if args.evaluation else 'sale bans/rewards: next learner update boundary; pools: next episode',plan=new)
        if scaled is not None:report['scaled_round_weights']=scaled
        print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
