"""Calibrate four frozen teachers only; creates no student or training run."""
import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.set_defaults(config=Path('configs/training/distill.json'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gpu',type=int)
    p.add_argument('--detach',action='store_true',help='start an independent calibration process and return its PID')
    a=p.parse_args()
    config_path=a.config if a.config.is_absolute() else ROOT/a.config
    config=json.loads(config_path.read_text('utf8'))
    a.output.mkdir(parents=True,exist_ok=True)
    if a.detach:
        arguments=[x for x in sys.argv[1:] if x!='--detach']
        with (a.output/'calibration.log').open('a') as log:
            process=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),*arguments],stdin=subprocess.DEVNULL,
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        from sc2shop.rl.monitoring import atomic_json
        atomic_json(a.output/'launcher.json',dict(pid=process.pid,source=str(ROOT)))
        print(json.dumps(dict(phase='started',pid=process.pid,output=str(a.output))),flush=True)
        return 0
    if not os.environ.get('SC2_ROUTER_CALIBRATION_ENVIRONMENT'):
        from sc2shop.launching.gpu import jax_environment
        environment=jax_environment(a.root,ROOT,config)
        environment['SC2_ROUTER_CALIBRATION_ENVIRONMENT']='1'
        os.execve(sys.executable,[sys.executable,str(Path(__file__).resolve()),*sys.argv[1:]],environment)
    if 'environment_source' in config:
        config['environment']=json.loads(Path(config['environment_source']).read_text('utf8'))['environment']
    elif isinstance(config.get('environment'),str):
        from sc2shop.distillation.environment import load_environment
        config['environment']=load_environment(ROOT,config['environment'])
    teachers=config['teachers']
    if len(teachers)!=4 or [t['name'] for t in teachers]!=['T','P','Z','N'] or any(t.get('hero') for t in teachers):
        raise ValueError('Calibration requires exactly T/P/Z/N base teachers in that order')
    for t in teachers:
        # Relative checkpoint paths are inside --root; a missing checksum is pinned here.
        if not Path(t['checkpoint']).is_absolute(): t['checkpoint']=str(a.root/t['checkpoint'])
        actual=hashlib.sha256(Path(t['checkpoint']).read_bytes()).hexdigest()
        if t.get('sha256') and actual!=t['sha256']:raise ValueError('Teacher checksum differs: '+t['name'])
        t['sha256']=actual
    from sc2shop.launching.resources import inspect_host,choose,reserve
    plan=choose(inspect_host((),a.root),'train',None if a.gpu is None else [a.gpu],None,8192)
    from sc2shop.rl.monitoring import atomic_json
    with reserve(a.root,plan):
        os.environ['CUDA_VISIBLE_DEVICES']=plan['gpus'][0]['uuid'];os.sched_setaffinity(0,set(plan['learner_cpus']))
        import torch
        torch.set_num_threads(len(plan['learner_cpus']))
        from sc2shop.gpu.runtime import DeviceStorage
        from sc2shop.gpu.evaluation import FullEvaluator,device_options
        from sc2shop.gpu.merged_distillation import Router
        from sc2shop.gpu.router_calibration import calibrate,calibration_heroes
        from sc2shop.rl.evaluation_pool import formal_pool
        profile=formal_pool(config['environment'])
        # Observation layout follows the teachers (all four share one encoding).
        encodings={torch.load(t['checkpoint'],map_location='cpu',weights_only=False)['architecture'].get('observation_encoding','descriptors') for t in teachers}
        if len(encodings)!=1:raise ValueError('Teachers use different observation encodings: '+str(sorted(encodings)))
        profile.setdefault('gpu_observation_encoding',encodings.pop())
        atomic_json(a.output/'config.json',config)
        atomic_json(a.output/'profile.json',profile)
        atomic_json(a.output/'resources.json',plan)
        def record(report):
            atomic_json(a.output/'progress.json',report)
            last=report['history'][-1] if report.get('history') else {}
            print(json.dumps(dict(phase=report['phase'],iteration=last.get('iteration'),shares=last.get('shares'),scales=last.get('scales'))),flush=True)
        try:
            with tempfile.TemporaryDirectory(prefix='router-calibration-') as temp:
                count=len(calibration_heroes())
                env=DeviceStorage(count*config.get('calibration_per_hero',32),temp,**device_options(profile))
                confirmation=DeviceStorage(count*config.get('confirmation_per_hero',64),temp,**device_options(profile))
                router=Router(env,teachers,config.get('router_scales',[1.,1.,1.,1.]))
                result=calibrate(router,FullEvaluator(env,temp,profile),FullEvaluator(confirmation,temp,profile),
                    seed=config['seed'],target=config['router_target'],iterations=config.get('calibration_iterations',48),
                    tolerance=config.get('calibration_tolerance',.015),confirmation_tolerance=config.get('confirmation_tolerance',.02),
                    neutral_share_range=config.get('neutral_share_range'),record=record)
                result.update(teachers=teachers,scoring_revision=profile['live_rules_effective']['revision'])
                atomic_json(a.output/'router.json',result)
                print(json.dumps(dict(passed=True,scales=result['scales'],shares=result['confirmation_shares'])),flush=True)
        except Exception as e:
            atomic_json(a.output/'failure.json',dict(error=str(e)));raise
    return 0


if __name__=='__main__':sys.exit(main())
