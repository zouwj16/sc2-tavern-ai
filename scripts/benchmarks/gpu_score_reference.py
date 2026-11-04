"""Offline randomized board/reward comparison against the native rules."""
import argparse
import ctypes as C
import json
import os
from pathlib import Path
import random
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def run(args):
    import numpy as np
    import torch
    from sc2shop.gpu.runtime import DeviceStorage, StaticTables
    from sc2shop.gpu import runtime
    from sc2shop.native.state import Card, Unit
    from sc2shop.native.heroes import NAMES
    from sc2shop.rl.native_environment import NativeTrainingEnv
    torch.set_num_threads(1)
    profile=json.loads(args.config.read_text())
    live=profile['initial_live_rules']['permanent']
    env=DeviceStorage(args.cases, args.build, reward_parameters=live['reward_parameters'], unit_values=live['unit_values'])
    source=Path(runtime.__file__).parent
    library=args.output/'score_cases.so'
    subprocess.run([runtime.NVCC,'-O1','-Xptxas','-O1','--use_fast_math','-std=c++17','-arch='+runtime.cuda_arch(),'-shared','-Xcompiler','-fPIC',
        '-I',str(args.build),'-I',str(source),str(source/'score_cases.cu'),'-o',str(library)], check=True)
    lib=C.CDLL(str(library))
    lib.score_cases.argtypes=[C.c_void_p,C.POINTER(StaticTables),C.c_void_p,C.c_void_p,C.c_int,C.c_void_p]
    native=NativeTrainingEnv(power_scoring_v7=True,power_auras_v8=True,early_tavern_bonuses=(0,0,0))
    native.reset(0)
    native.live_reward_parameters=live['reward_parameters']
    native.power_unit_values=dict(native.power_unit_values, **live['unit_values'])
    from sc2shop.native.crowd_diminishing import enabled_kinds
    native.live_crowd_kinds=enabled_kinds(live['reward_parameters'])
    rules=native.rules
    ids=sorted(rules.templates)
    rng=random.Random(71128)
    rows=np.zeros((args.cases,7,224),np.int32)
    heroes=np.zeros(args.cases,np.int32)
    expected=np.zeros(args.cases,np.float64)
    labels=[]
    kinds=['Marine','Marauder','Zealot','Zergling','Hydralisk','Roach','SiegeTank','Thor','Ultralisk2','KerriganChar','KerriganGhostLab',
           'Tempest2','VoidRay','Reactor','TechLab','Pylon','VoidPylon','ZeratulVoidAiur01','Raynor01','HotSLeviathan','ArbiterMP']
    for i in range(args.cases):
        hero=(i//40)%6
        heroes[i]=[0,11,12,13,18,20][hero] if i<480 else rng.randrange(49)
        native.state.hero=NAMES[heroes[i]-1] if heroes[i] else ''
        native.state.hero_state={'forge_points':80}
        native.state.board=[None]*8
        native.state.positions={k:list(v) for k,v in rules.observation_defaults['positions'].items()}
        count=1 if i<480 else rng.randrange(1,8)
        label=[]
        for s in range(1,count+1):
            id=ids[i%len(ids)] if i<240 else rng.choice(ids)
            card=Card.from_template(rules.templates[id],s)
            if i>=240:
                selected=rng.sample(kinds,rng.randrange(1,5))
                card.units=[Unit(rng.choice(selected)) for _ in range(rng.randrange(1,201))]
            card.upgrades=[i%40+1] if i<480 else rng.choices(range(1,41),k=rng.randrange(11))
            card.custom2=0 if i<480 else rng.randrange(9)
            card.custom6=0 if i<480 else rng.randrange(4)
            card.unit_type3=i>=480 and rng.random()<.15
            if i>=480:card.gold=rng.random()<.2
            sac=rng.randrange(5000) if i>=480 and 1 in card.upgrades else 0
            hp=rng.randrange(50000) if i>=480 and any(u.type.startswith('Kerrigan') for u in card.units) else 0
            native.state.positions['gv_献祭卡牌额外资源'][s]=sac
            native.state.positions['gv_献祭生命值'][s]=hp
            native.state.board[s]=card
            row=rows[i,s-1];row[:9]=(id,len(card.units),len(card.upgrades),int(card.gold)|int(card.sale_protected)*2|int(card.evolved3)*4|int(card.unit_type3)*8|int(card.units2)*16,card.custom2,card.custom6,sac,hp,0)
            row[14:14+len(card.units)]=[env.metadata.units[u.type] for u in card.units]
            row[214:214+len(card.upgrades)]=card.upgrades
            label.append(dict(template=id,upgrades=card.upgrades,units=len(card.units)))
        native.invalidate_step_scores()
        expected[i]=native.power()
        labels.append(dict(hero=int(heroes[i]),cards=label))
    seeds=torch.arange(args.cases,device='cuda',dtype=torch.int64)
    env.reset(seeds,torch.from_numpy(heroes).cuda(),torch.full((args.cases,),8190,device='cuda',dtype=torch.int32))
    fixtures=torch.from_numpy(rows).cuda(); actual=torch.empty(args.cases,device='cuda')
    lib.score_cases(env.state.data_ptr(),C.byref(env.arguments),fixtures.data_ptr(),actual.data_ptr(),args.cases,env.stream())
    actual=actual.cpu().numpy()
    error=np.abs(actual-expected);relative=error/np.maximum(1,np.abs(expected))
    bad=np.where(error>np.maximum(.05,np.abs(expected)*2e-5))[0]
    report=dict(cases=args.cases,passed=not len(bad),failures=len(bad),max_absolute_error=float(error.max()),max_relative_error=float(relative.max()),
        examples=[dict(index=int(i),expected=float(expected[i]),actual=float(actual[i]),relative=float(relative[i]),**labels[i]) for i in sorted(bad,key=lambda i:-relative[i])[:30]])
    (args.output/'score-reference.json').write_text(json.dumps(report,indent=2)+'\n')
    np.savez(args.output/'score-fixtures.npz',cases=rows,heroes=heroes,expected=expected,actual=actual)
    print(json.dumps(report),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--build',type=Path,required=True);p.add_argument('--config',type=Path,required=True)
    p.add_argument('--cases',type=int,default=1024);args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    from sc2shop.launching.resources import inspect_host,reserve
    from sc2shop.gpu.resources import diagnostic_plan
    plan=diagnostic_plan(inspect_host(lock_root=args.root),args.root)
    with reserve(args.root,plan):
        os.sched_setaffinity(0,set(plan['learner_cpus']));os.environ['CUDA_VISIBLE_DEVICES']='7';run(args)


if __name__=='__main__':main()
