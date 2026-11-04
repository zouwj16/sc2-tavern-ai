"""Small executable integration example: python -m sc2shop --rounds 3."""
import argparse
import json
from .env import ShopEnv,Action


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=7)
    parser.add_argument('--rounds',type=int,default=3)
    parser.add_argument('--root')
    args=parser.parse_args()
    env=ShopEnv(root=args.root,max_rounds=args.rounds)
    obs,info=env.reset(seed=args.seed)
    print(json.dumps({'event':'reset','round':obs['round'],'minerals':obs['minerals'],'fidelity':info['fidelity']}))
    # A short executable example, not a learning policy or performance claim.
    if Action('buy',1) in env.legal_actions():env.step(Action('buy',1))
    while not env.truncated:
        legal=env.legal_actions()
        action=Action('end_turn') if Action('end_turn') in legal else legal[0]
        obs,reward,_,truncated,info=env.step(action)
        print(json.dumps({'action':action.__dict__,'round':obs['round'],'minerals':obs['minerals'],
                          'gas':obs['gas'],'reward':reward,'truncated':truncated}))


if __name__=='__main__':main()
