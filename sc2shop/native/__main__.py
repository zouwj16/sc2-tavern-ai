"""Run a standalone handwritten economy episode without the legacy runtime."""
from sc2shop.rounds import TRAINING_ROUNDS
import argparse
import json
import random

from .environment import NativeEconomy


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=17)
    parser.add_argument('--packs',type=int,nargs='+')
    parser.add_argument('--actions',type=int,nargs='*',help='Compatible action IDs to execute')
    parser.add_argument('--random-episode',action='store_true',help='Uniform legal actions through round 16')
    args=parser.parse_args()
    env=NativeEconomy(packs=args.packs)
    env.reset(args.seed)
    if args.actions is not None:
        for action in args.actions:
            env.step(action)
    elif args.random_episode:
        chooser=random.Random(args.seed ^ 0x524546)
        while not env.state.done:
            env.step(chooser.choice([i for i,legal in enumerate(env.action_mask()) if legal]))
    else:
        for _ in range(TRAINING_ROUNDS):
            env.step(0)
    print(json.dumps(dict(seed=args.seed,round=env.state.round,done=env.state.done,
                          power=env.power(),actions=env.state.trace,**env.info()),ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
