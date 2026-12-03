"""Held-out prepared-card deployment and terminal contribution probe."""
import argparse,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def main():
 p=argparse.ArgumentParser()
 for k in ('root','checkpoint','bank','output'):p.add_argument('--'+k,type=Path,required=True)
 p.add_argument('--profile',default='configs/training/ppo.json')
 a=p.parse_args()
 from sc2shop.launching.resources import inspect_host,choose,reserve
 plan=choose(inspect_host(lock_root=a.root),'train')
 with reserve(a.root,plan):
  os.environ['CUDA_VISIBLE_DEVICES']=plan['gpus'][0]['uuid'];os.sched_setaffinity(0,set(plan['learner_cpus']));run(a)
def run(a):
 import torch,jax
 from sc2shop.launching.gpu import training_profile
 from sc2shop.gpu.runtime import DeviceStorage
 from sc2shop.gpu.evaluation import device_options,FullEvaluator
 from sc2shop.gpu.distillation import student,DistillationLearner
 from sc2shop.gpu.hero_scope import prepare_hero_slots
 from sc2shop.gpu.scenarios import file_sha
 from sc2shop.native.combat_power import final_card_power
 torch.set_num_threads(2);a.output.mkdir(parents=True,exist_ok=False)
 ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False);ck,_=prepare_hero_slots(ck)
 torch.save(ck,a.output/'policy.pt')
 bank=torch.load(a.bank,map_location='cpu',weights_only=False)
 profile=training_profile(json.loads((ROOT/a.profile).read_text('utf8')))
 profile['gpu_observation_encoding']=ck['architecture']['observation_encoding']
 d=DeviceStorage(len(bank['worlds']),a.output/'kernels',pool_copies=profile['live_rules_effective']['pool_copies'],**device_options(profile))
 ev=FullEvaluator(d,a.output/'kernels',profile);W=ev.inspector.layout['World'];D=ev.inspector.layout['Card']
 learner=DistillationLearner(student(d,ck['architecture']));learner.restore({'params':ck.get('jax_learner',{}).get('params',ck['model'])})
 labels=bank['targets'].cuda();indices=[(W['board']+s*D['size']+D['template_id'])//4 for s in range(1,8)];present=[(W['board']+s*D['size']+D['present'])//4 for s in range(1,8)]
 report=dict(update=ck['update'],checkpoint=str(a.checkpoint),snapshot_sha256=file_sha(a.output/'policy.pt'),bank_sha256=file_sha(a.bank),action_mode='sampled',main_definition='target card ranks in top 3 by terminal final card power',modes={})
 for mode,bans in [('training_bans',[114,118]),('unrestricted',[])]:
  torch.manual_seed(2026110919);d.set_banned_card_sales(bans);d.state.copy_(bank['worlds'].cuda());seen=torch.zeros(d.batch,dtype=torch.bool,device='cuda');first=torch.zeros(d.batch,dtype=torch.int32,device='cuda')
  for tick in range(2500):
   v=d.state.view(torch.int32);on=((v[:,indices]==labels[:,None])&(v[:,present]>0)).any(1);first=torch.where(on&~seen,v[:,W['round']//4],first);seen|=on
   if tick%16==0 and bool(v[:,W['done']//4].all()):break
   obs=d.observe();logits=torch.utils.dlpack.from_dlpack(learner.predict(learner.params,*(jax.dlpack.from_dlpack(t) for t in obs))[0]);actions=torch.multinomial(logits.softmax(-1),1).squeeze(-1);d.advance(actions,d.rewards,d.dones,autoreset=False)
  else:raise RuntimeError('Probe exceeded step bound')
  rows=[]
  for i,row in enumerate(d.state.cpu().numpy()):
   n=ev.inspector.load(row,ev.native);target=int(bank['targets'][i]);powers=[final_card_power(n,c,n.state.positions['gv_献祭卡牌额外资源'][s]) for s,c in enumerate(n.state.board) if s]
   slots=[s for s,c in enumerate(n.state.board) if s and c and c.template_id==target];power=max([powers[s-1] for s in slots],default=0);rank=1+sum(x>power for x in powers) if slots else None
   rows.append(dict(target=target,source_id=int(bank['source_ids'][i]),ever_board=bool(seen[i]),first_round=int(first[i]),terminal_board=bool(slots),terminal_reserve=target in n.state.shop[9:15],power=power,power_share=sum(powers[s-1] for s in slots)/max(sum(powers),1),top3=bool(slots and rank<=3),units=sum(len(n.state.board[s].units) for s in slots)))
  (a.output/(mode+'.json')).write_text(json.dumps(rows),encoding='utf8')
  summary={}
  for target in (114,118):
   r=[x for x in rows if x['target']==target];summary[target]=dict(n=len(r),**{k:sum(x[k] for x in r) for k in ('ever_board','terminal_board','terminal_reserve','top3')},mean_power=sum(x['power'] for x in r)/len(r),mean_share=sum(x['power_share'] for x in r)/len(r),mean_units=sum(x['units'] for x in r)/len(r))
  report['modes'][mode]=summary;print(json.dumps(report),flush=True);(a.output/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf8')
if __name__=='__main__':main()
