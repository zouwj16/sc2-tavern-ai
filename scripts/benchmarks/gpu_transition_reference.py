"""Compare deterministic transitions from identical reached device states."""
import argparse
import json
import os
from pathlib import Path
import random
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


class CountRandom(random.Random):
    calls=0
    def random(self):self.calls+=1;return super().random()
    def getrandbits(self,n):self.calls+=1;return super().getrandbits(n)


def signature(env,metadata):
    state=env.state
    def card(c):
        if c is None:return None
        return dict(template=c.template_id,tier=c.tier,race=c.race,identity=c.identity,subtype=c.subtype,
            gold=c.gold,protected=c.sale_protected,projection=c.unit_type3,behavior=c.behavior,
            units=[u.type for u in c.units],upgrades=list(c.upgrades),custom=list(c.custom),
            custom_other=[c.custom2,c.custom3,c.custom4,c.custom5,c.custom6],
            artanis=c.artanis_guard,dark=c.dark_container,warps=c.war_pig_warps)
    return dict(board=[card(c) for c in state.board],shop=list(state.shop),
        player={k:state.player[k] for k in metadata.players},
        positions={k:list(state.positions[k]) for k in metadata.positions},
        hero_state={k:state.hero_state.get(k,0) for k in metadata.hero_fields},
        round=state.round,turn_steps=env.turn_steps)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','output','build','config'):p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    from sc2shop.launching.resources import inspect_host,reserve
    from sc2shop.gpu.resources import diagnostic_plan
    plan=diagnostic_plan(inspect_host(lock_root=args.root),args.root)
    with reserve(args.root,plan):
        os.sched_setaffinity(0,set(plan['learner_cpus']));os.environ['CUDA_VISIBLE_DEVICES']='7'
        import numpy as np
        import torch
        from sc2shop.gpu.runtime import DeviceStorage
        from sc2shop.gpu.training import Policy
        from sc2shop.gpu.diagnostics import Inspector,action_id
        from sc2shop.rl.native_environment import NativeTrainingEnv
        torch.set_num_threads(1);torch.manual_seed(20261025)
        profile=json.loads(args.config.read_text());config=profile['config'];live=profile['initial_live_rules']['permanent'];n=96
        env=DeviceStorage(n,args.build,pool_copies=live['card_pool_copies'],unit_values=live['unit_values'],reward_parameters=live['reward_parameters'],round_score_weights=config['round_score_weights'])
        env.reset(torch.arange(n,device='cuda',dtype=torch.int64)+37,torch.arange(n,device='cuda',dtype=torch.int32)%48+1,torch.full((n,),8190,device='cuda',dtype=torch.int32))
        inspector=Inspector(env,args.build);policy=Policy(env.feature_count,len(env.metadata.units)+1).cuda()
        native=NativeTrainingEnv(power_scoring_v7=True,power_auras_v8=True,freeze_end_turn=True,turn_action_limit=100,early_tavern_bonuses=(0,0,0),round_score_weights=config['round_score_weights'])
        native.reset(0)
        checked=0;random_skips=0;failures=[];kinds={}
        for step in range(512):
            obs=env.observe()
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):logits,_=policy(*obs)
            if step%3==0:logits[:,64]+=.08
            actions=logits.argmax(-1);expected={}
            if step%8==0:
                rows=env.state.cpu().numpy();selected=actions.cpu().tolist()
                for i in range(n):
                    a=selected[i]
                    # Round queues and random draws are separately covered by
                    # episode tests; this comparison isolates deterministic rules.
                    if a==0 or a==1 or a>=53:continue
                    inspector.load(rows[i],native)
                    if native.state.target or native.state.choices:continue
                    native.state.target_queue=[]
                    action=next(x for x in native.legal_actions() if action_id(x)==a)
                    rng=CountRandom(71);native.rng=rng
                    native._apply(action)
                    if rng.calls:random_skips+=1;continue
                    expected[i]=(signature(native,env.metadata),action.kind)
            env.step(actions)
            if expected:
                after=env.state.cpu().numpy()
                for i,(wanted,kind) in expected.items():
                    inspector.load(after[i],native);actual=signature(native,env.metadata);checked+=1;kinds[kind]=kinds.get(kind,0)+1
                    if wanted!=actual:
                        diff={key:dict(expected=wanted[key],actual=actual[key]) for key in wanted if wanted[key]!=actual[key]}
                        failures.append(dict(step=step,world=i,hero=native.state.hero,action=kind,difference=diff))
                if failures:
                    np.savez(args.output/'transition-failure.npz',before=rows,after=after,actions=selected)
                    break
        report=dict(passed=not failures,checked=checked,action_kinds=kinds,random_skips=random_skips,failures=failures[:5])
        (args.output/'transition-reference.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k!='failures'}),flush=True)


if __name__=='__main__':main()
