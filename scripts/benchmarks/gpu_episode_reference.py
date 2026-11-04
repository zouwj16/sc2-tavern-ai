"""Native legal-mask and reward checks on states reached by GPU episodes."""
import argparse
import json
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','output','build','config'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--unit-encoding',choices=('ids','descriptors'),default='ids')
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
        profile=json.loads(args.config.read_text());config=profile['config'];live=profile['initial_live_rules']['permanent']
        n=96
        env=DeviceStorage(n,args.build,pool_copies=live['card_pool_copies'],unit_values=live['unit_values'],
            reward_parameters=live['reward_parameters'],round_score_weights=config['round_score_weights'],unit_encoding=args.unit_encoding)
        env.reset(torch.arange(n,device='cuda',dtype=torch.int64)+73,torch.arange(n,device='cuda',dtype=torch.int32)%48+1,torch.full((n,),8190,device='cuda',dtype=torch.int32))
        inspector=Inspector(env,args.build)
        policy=Policy(env.feature_count,len(env.metadata.units)+1,compact_units=args.unit_encoding=='descriptors').cuda()
        native=NativeTrainingEnv(power_scoring_v7=True,power_auras_v8=True,freeze_end_turn=True,turn_action_limit=100,
                                 early_tavern_bonuses=(0,0,0),round_score_weights=config['round_score_weights'])
        native.reset(0);native.live_reward_parameters=live['reward_parameters'];native.power_unit_values=dict(native.power_unit_values,**live['unit_values'])
        from sc2shop.native.crowd_diminishing import enabled_kinds
        native.live_crowd_kinds=enabled_kinds(live['reward_parameters'])
        completed=0;checked=0;max_relative=0;failures=[]
        for step in range(768):
            obs=env.observe()
            assert bool(obs[3].any(-1).all()),('empty actions',step)
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):logits,_=policy(*obs)
            # Two policies broaden the reached states, including hero skills.
            if step%3==0:logits[:,64]+=.08
            actions=logits.argmax(-1)
            if step%16==0:
                rows=env.state.cpu().numpy();masks=obs[3].cpu().numpy();encoded=[x.cpu().numpy() for x in obs[:3]]
                for i in range(n):
                    encoded_reference=inspector.observation(rows[i])
                    np.testing.assert_allclose(encoded[0][i],encoded_reference[0],rtol=.001,atol=.0005)
                    np.testing.assert_array_equal(encoded[1][i],encoded_reference[1]);np.testing.assert_array_equal(encoded[2][i],encoded_reference[2])
                    inspector.load(rows[i],native);expected={action_id(a) for a in native.legal_actions()};actual=set(np.flatnonzero(masks[i]));checked+=1
                    if expected!=actual:failures.append(dict(kind='mask',step=step,world=i,hero=native.state.hero,expected=sorted(map(int,expected)),actual=sorted(map(int,actual))))
                    power=native.power()
                    remaining=sum(config['round_score_weights'][native.state.round-1:])
                    # Potential is the already-computed post-transition power;
                    # reads do not add another reward kernel to the hot path.
                    offset=inspector.layout['World']['potential']
                    potential=float(np.frombuffer(rows[i],np.float32,count=1,offset=offset)[0])
                    gpu_power=potential*config['scale']/remaining
                    relative=abs(gpu_power-power)/max(1,abs(power));max_relative=max(max_relative,relative)
                    if abs(gpu_power-power)>max(.1,abs(power)*2e-5):failures.append(dict(kind='score',step=step,world=i,hero=native.state.hero,expected=power,actual=gpu_power,relative=relative))
                if failures:
                    np.savez(args.output/'failed-states.npz',states=rows,masks=masks)
                    break
            _,reward,done=env.step(actions)
            assert bool(torch.isfinite(reward).all()),('reward',step)
            completed+=int(done.sum())
            if (step+1)%128==0:print(json.dumps(dict(step=step+1,checked=checked,completed=completed,max_relative=max_relative)),flush=True)
        report=dict(passed=not failures,unit_encoding=args.unit_encoding,checked_states=checked,completed_episodes=completed,max_relative_score_error=max_relative,failures=failures[:25])
        (args.output/'episode-reference.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
