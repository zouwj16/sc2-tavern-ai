"""Replay a captured CUDA environment with recorded actions, without running the policy.

python scripts/diagnose_cuda.py INCIDENT [--gpu 5] [--batch-index 123] [--repeat 2]
The original sealed runtime is required. This creates no training run and changes no checkpoint.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('incident',type=Path)
    parser.add_argument('--gpu',type=int)
    parser.add_argument('--runtime',type=Path)
    parser.add_argument('--batch-index',type=int)
    parser.add_argument('--steps',type=int)
    parser.add_argument('--repeat',type=int,default=1)
    parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args()
    incident=args.incident.resolve()
    failure=json.loads((incident/'failure.json').read_text('utf8'))
    runtime=(args.runtime or Path(failure['runtime'])).resolve()
    # The worker imports the frozen environment, never the maintenance checkout's env.
    sys.path.insert(0,str(runtime if args.worker else ROOT))
    from sc2shop.launching.gpu import check_seal, jax_environment
    check_seal(runtime)
    expected=failure.get('runtime_seal_sha256')
    if expected and hashlib.sha256((runtime/'RUNTIME.json').read_bytes()).hexdigest()!=expected:
        raise ValueError('Captured runtime identity differs')
    config=json.loads((runtime/'configs/training/launch-gpu-rl.json').read_text('utf8'))
    root=Path(config['root'])
    if not args.worker:
        from sc2shop.launching.resources import inspect_host,choose,reserve
        plan=choose(inspect_host((),root),'train',None if args.gpu is None else [args.gpu])
        environment=jax_environment(root,runtime,config)
        environment.update(CUDA_VISIBLE_DEVICES=plan['gpus'][0]['uuid'],
                           SC2_DIAG_CPUS=','.join(map(str,plan['learner_cpus'])))
        arguments=[str(incident),'--runtime',str(runtime),'--repeat',str(args.repeat),'--worker']
        for name,value in (('--batch-index',args.batch_index),('--steps',args.steps)):
            if value is not None:arguments.extend([name,str(value)])
        with reserve(root,plan) as leases:
            return subprocess.call([sys.executable,str(Path(__file__).resolve()),*arguments],
                cwd=runtime,env=environment,pass_fds=leases.descriptors)
    os.sched_setaffinity(0,{int(v) for v in os.environ['SC2_DIAG_CPUS'].split(',')})
    import torch
    torch.set_num_threads(len(os.sched_getaffinity(0)))
    from sc2shop.gpu.runtime import DeviceStorage
    from sc2shop.gpu.evaluation import device_options
    checkpoint=incident/'boundary.pt'
    saved=torch.load(checkpoint,map_location='cpu',mmap=True,weights_only=False)
    worlds=saved['worlds'];actions=saved['fault_replay']['actions']
    available=0 if actions is None else len(actions)
    steps=available if args.steps is None else args.steps
    if args.repeat<1 or not 0<=steps<=available:raise ValueError('Repeat must be positive; steps must fit the captured action prefix')
    if args.batch_index is not None:
        if not 0<=args.batch_index<len(worlds):raise ValueError('Invalid captured world index')
        i=args.batch_index;worlds=worlds[i:i+1]
        if actions is not None:actions=actions[:,i:i+1]
    evaluation=saved.get('replay_kind')=='evaluation'
    phase=dict(operation='initialization',step=0)
    try:
        with tempfile.TemporaryDirectory(prefix='cuda-fault-replay-') as temp:
            profile=saved['applied_profile']
            env=DeviceStorage(len(worlds),temp,pool_copies=profile['live_rules_effective']['pool_copies'],**device_options(profile))
            if evaluation:
                import ctypes as C
                from sc2shop.gpu.evaluation import FullEvaluator
                evaluator=FullEvaluator(env,temp,profile)
            hashes=[]
            for repeat in range(args.repeat):
                phase.update(operation='restore',step=0,repeat=repeat)
                env.state.copy_(worlds);torch.cuda.synchronize()
                if evaluation:
                    reports=saved['evaluation_reports']
                    if args.batch_index is not None:reports=reports[args.batch_index:args.batch_index+1]
                    evaluator.reports.copy_(reports)
                for step in range(steps):
                    phase.update(operation='env.observe',step=step)
                    env.observe();torch.cuda.synchronize()
                    action=actions[step].to(env.state.device)
                    phase['operation']='env.advance'
                    if evaluation:
                        env.library.evaluate_metrics_step_batch(env.state.data_ptr(),C.byref(env.arguments),C.byref(env.rules),
                            action.data_ptr(),env.rewards.data_ptr(),env.dones.data_ptr(),env.metrics.data_ptr(),env.batch,
                            evaluator.reports.data_ptr(),evaluator.race_values.data_ptr(),env.stream())
                    else:env.advance(action,env.rewards,env.dones)
                    torch.cuda.synchronize()
                phase.update(operation='env.observe',step=steps)
                env.observe();torch.cuda.synchronize()
                hashes.append(hashlib.sha256(env.state.cpu().numpy().tobytes()).hexdigest())
            result=dict(passed=len(set(hashes))==1,root_cause='unconfirmed',policy_bypassed=True,
                captured_update=saved['updates'],replay_kind='evaluation' if evaluation else 'training',worlds=len(worlds),action_steps=steps,repeat=args.repeat,world_sha256=hashes)
            print(json.dumps(result),flush=True)
            return 0 if result['passed'] else 1
    except Exception as error:
        # Never try to download state after the CUDA context has failed.
        print(json.dumps(dict(passed=False,at=phase,error=str(error),root_cause='unconfirmed')),flush=True)
        return 1


if __name__=='__main__':sys.exit(main())
