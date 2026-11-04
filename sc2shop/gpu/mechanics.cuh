#pragma once
#include "units.cuh"
namespace tavern {
__device__ void Engine::gain_dark(int slot,int count){
 if(!count)return;auto& c=w.board[slot];c.custom[21]+=count;
 if(count>0){
  emit({DARK_SELF,slot,nullptr},1u<<slot);int fleet=0;
  for(int i=1;i<=7;i++)if(live(w.board[i])&&has_role(w.board[i],100)){fleet=i;break;}
  if(fleet==slot){int forwarded=count*(golden(w.board[slot])?2:1);
   for(int i=1;i<=7;i++)if(live(w.board[i])&&i!=slot&&i!=p(w,"gv_玩家正在出售的卡牌")&&dark_container(w.board[i]))gain_dark(i,forwarded);
  }
  emit({DARK_ANY,slot,nullptr});
 }
}
__device__ void Engine::lost_card(int slot,const Card& card){
 pos(w,"gv_献祭卡牌额外资源",slot)=pos(w,"gv_献祭生命值",slot)=0;
 if(card.template_id==-1||card.template_id==-2)return;
 unsigned receivers=adjacent(slot);
 for(int i=1;i<=7;i++)if((receivers&(1u<<i))&&dark_container(w.board[i]))gain_dark(i,card.tier>3?2:1);
}
__device__ void Engine::remove_card(int slot,bool give_back,bool notify){
 auto& c=w.board[slot];if(!c.present)return;
 if(give_back&&c.template_id>0)for(int i=0,n=golden(c)?3:1;i<n;i++)return_card(w,t,c.template_id);
 w.retired[slot]=c;w.retired[slot].template_id=0;w.retired[slot].identity=5;w.retired[slot].location=0;
 c.present=0;pos(w,"gv_空降计数器",slot)=0;
 if(notify)lost_card(slot,w.retired[slot]);
 if(w.player[P_SELECTED_CARD]==slot)w.player[P_SELECTED_CARD]=0;
 p(w,"gv_是否需要重载挂件")=1;p(w,"gv_反应堆额外生产已更新")=0;
}
__device__ unsigned Engine::ensure_egg(){
 unsigned eggs=0;for(int i=1;i<=7;i++)if(live(w.board[i])&&w.board[i].template_id==-1)eggs|=1u<<i;
 if(!eggs)for(int i=1;i<=7;i++)if(!w.board[i].present){
  auto& c=w.board[i];c={};c.present=1;c.template_id=-1;c.race=1;c.identity=7;c.location=i;c.flags=GOLD;c.behavior=EGG;
  w.next_board_id+=2;c.instance_id=w.next_board_id;w.player[P_LAST_ENTERED]=i;
  pos(w,"gv_献祭卡牌额外资源",i)=pos(w,"gv_献祭生命值",i)=0;eggs=1u<<i;break;
 }return eggs;
}
__device__ void Engine::spawn(Batch batch,int origin){
 unsigned eggs=ensure_egg();for(int s=1;s<=7;s++)if(eggs&(1u<<s)){
  award(1u<<s,batch);emit({SPAWN_SELF,s,nullptr},1u<<s);emit({SPAWN_ANY,s,nullptr});
 }
}
__device__ void Engine::spawn_callback(Batch batch,int origin,bool left_only){
 bool positive=false;for(int j=0;j<batch.count;j++)positive|=batch.units[j].count>0;
 unsigned eggs=positive?ensure_egg():0;if(left_only)eggs&=-eggs;
 for(int j=0;j<batch.count;j++)for(int k=0;k<batch.units[j].count;k++)for(int s=1;s<=7;s++)if(eggs&(1u<<s))grant(s,batch.units[j].id,1);
 emit({SPAWN_SELF,origin,nullptr},1u<<origin);emit({SPAWN_ANY,origin,nullptr});
}
__device__ void Engine::hatch(int origin,Batch batch){
 unsigned neighbors=adjacent(origin,w.hero==24?-1:1);int targets[3],n=0;
 for(int i=1;i<=7;i++)if(neighbors&(1u<<i))targets[n++]=i;
 int zagara=aura(44);if(zagara){if(golden(w.board[zagara]))award(1u<<zagara,{1,{{U_BroodLord,1}}});targets[n++]=zagara;}
 int hatchery=aura(34);
 for(int i=0;i<n;i++){
  int s=targets[i];Batch adjusted=batch;
  if(s==hatchery&&adjusted.count)adjusted.units[0].count+=golden(w.board[s])?3:2;
  for(int j=0;j<adjusted.count;j++)if(economic(t,adjusted.units[j].id)>economic(t,w.highest_hatched))w.highest_hatched=adjusted.units[j].id;
  award(1u<<s,adjusted);emit({HATCH_SELF,s,nullptr},1u<<s);emit({HATCH_ANY,s,nullptr});
 }
}
__device__ void Engine::hatch_same(int slot,int kind,int count){
 grant(slot,kind,count);if(economic(t,kind)>economic(t,w.highest_hatched))w.highest_hatched=kind;
 emit({HATCH_SELF,slot,nullptr},1u<<slot);emit({HATCH_ANY,slot,nullptr});
}
__device__ void Engine::hatch_bulk(int origin,int kind,int count,bool extra_zagara,bool extra_positive){
 unsigned neighbors=adjacent(origin,w.hero==24?-1:1);int targets[3],n=0;
 for(int i=1;i<=7;i++)if(neighbors&(1u<<i))targets[n++]=i;
 int zagara=aura(44);if(zagara){if(golden(w.board[zagara]))grant(zagara,U_BroodLord,1);targets[n++]=zagara;}
 int hatchery=aura(34);
 for(int i=0;i<n;i++){
  int s=targets[i],bonus=s==hatchery?(golden(w.board[s])?3:2):0;hatch_same(s,kind,count+bonus);
  if(extra_zagara&&zagara&&golden(w.board[zagara]))grant(zagara,U_BroodLord,1);
 }
 if(extra_positive&&count>0&&zagara&&golden(w.board[zagara]))grant(zagara,U_BroodLord,1);
}
__device__ void Engine::hatch_egg(int slot){
 unsigned neighbors=adjacent(slot,w.hero==24?-1:1);if(__popc(neighbors)<2)return;
 auto& c=w.board[slot];uint16_t units[200];int count=0;
 for(int i=0;i<c.unit_count;i++){
  int u=c.units[i],flags=t.unit_flags[u];bool allowed=(flags&(1<<2))||(w.hero==34&&(flags&(1<<3))&&!(flags&(1<<6)));
  if(p(w,"gv_虫卵可孵化任何单位")||allowed)units[count++]=u;
 }
 int targets[3],n=0;for(int i=1;i<=7;i++)if(neighbors&(1u<<i))targets[n++]=i;
 int zagara=aura(44);if(zagara)targets[n++]=zagara;int hatchery=aura(34);
 for(int i=0;i<n;i++){
  int s=targets[i];for(int j=0;j<count;j++)hatch_same(s,units[j],1);
  if(count&&s==hatchery)hatch_same(s,units[count-1],golden(w.board[s])?3:2);
 }
 minerals(w,1);if(zagara&&golden(w.board[zagara]))award(1u<<zagara,{1,{{U_BroodLord,1}}});remove_card(slot);
}
__device__ unsigned Engine::warp_target(){
 unsigned mask=slots(2);for(int i=1;i<=7;i++)if((mask&(1u<<i))&&has_role(w.board[i],48))return 1u<<i;
 if(!mask)return 0;int index=bounded(w,__popc(mask));for(int i=0;i<index;i++)mask&=mask-1;return mask&-mask;
}
__device__ void Engine::warp(Batch batch,int repetitions){
 unsigned target=warp_target();if(!target)return;int s=__ffs(target)-1;
 for(int i=0;i<repetitions;i++){award(target,batch);emit({WARP_SELF,s,nullptr},target);emit({WARP_ANY,s,nullptr});}
}
__device__ void Engine::project(int slot){
 auto& c=w.board[slot];if(!(c.flags&PROJECTION)){c.flags|=PROJECTION;emit({GAIN_SHADOW_ANY,slot,nullptr});}
}
__device__ void Engine::gain_shadow(int slot){
 auto& c=w.board[slot];c.custom[25]=min(5,c.custom[25]+1);emit({GAIN_SHADOW_SELF,slot,nullptr},1u<<slot);
}
__device__ void Engine::projection_round(int slot){
 unsigned races=0;for(int i=1;i<=7;i++)if(live(w.board[i]))races|=1u<<w.board[i].race;
 int target=(races&16)?3:__popc(races&15)-1;auto& c=w.board[slot];
 if(c.custom[25]<target)gain_shadow(slot);else if(c.custom[25]>target&&c.custom[25]>0){c.custom[25]--;emit({LOSE_SHADOW_SELF,slot,nullptr},1u<<slot);}
}
__device__ void Engine::take_cards(int receiver,unsigned targets,bool inherit,bool notify){
 int ordered[7],count=0;for(int s=1;s<=7;s++)if(targets&(1u<<s))ordered[count++]=s;
 take_ordered(receiver,ordered,count,inherit,notify);
}
__device__ void Engine::take_ordered(int receiver,const int* candidates,int count,bool inherit,bool notify){
 int targets[7],n_targets=0;
 for(int i=0;i<count;i++)if(candidates[i]!=receiver&&w.board[candidates[i]].present)targets[n_targets++]=candidates[i];
 for(int i=0;i<n_targets;i++){
  int s=targets[i];
  emit({TAKEN_SELF,s,nullptr},1u<<s);auto& c=w.board[s];uint16_t units[200];int n=c.unit_count;for(int j=0;j<n;j++)units[j]=c.units[j];
  for(int j=0;j<n;j++)if(!(t.unit_flags[units[j]]&(1<<8)))grant(receiver,units[j],1);
 }
 for(int i=0;i<n_targets;i++){
  int s=targets[i];
  if(inherit){int upgrades[CARD_UPGRADES],n=w.board[s].upgrade_count;for(int j=0;j<n;j++)upgrades[j]=w.board[s].upgrades[j];for(int j=0;j<n;j++)add_upgrade(receiver,upgrades[j]);}
  if(notify){emit({TAKEN_ANY,s,nullptr});p(w,"gv_本回合夺取发生次数")++;}
  remove_card(s);
 }
}
__device__ void Engine::round_production(int slot){
 p(w,"gv_反应堆额外生产已更新")=1;auto& c=w.board[slot];if(!c.present)return;
 bool reactor=unit_count(c,U_Reactor),tech=unit_count(c,U_TechReactor);int eggs=unit_count(c,U_YagdraEggBig);
 if(reactor&&c.behavior==NORMAL){
  int product=0,second=0;
  for(int i=0;i<c.role_count&&!product;i++)switch(c.roles[i].template_id){
   case 2:case 6:product=U_Marine;break;case 7:product=U_Marauder;break;
   case 17:product=U_WarPig;second=U_Medivac;break;case 19:product=U_TaurenSpaceMarine;break;
   case 20:product=U_RaynorCommando;break;case 124:product=U_Spectre;break;
   case 128:product=U_Firebat;break;case 135:product=U_NovaSword;break;
  }
  if(product)award(1u<<slot,{1,{{product,(c.flags&GOLD)?2:1}}});
  if(second)award(1u<<slot,{1,{{second,(c.flags&GOLD)?2:1}}});
 }
 if(reactor&&c.behavior==OUTLAW)award(1u<<slot,{1,{{c.custom[24]>=5?U_WarPig:U_Marine,1}}});
 if(tech&&c.behavior==NORMAL)rapid(slot);
 if(w.player[P_MINERALS]>0)for(int i=0;i<eggs;i++){
  int id=draw(w,t,-min(6,(int)w.player[P_MINERALS]));
  if(id){for(int j=0,n=field(t,id,UNITS);j<n;j++){int u=t.template_units[id*200+j];if(u&&!(t.unit_flags[u]&(1<<7)))award(1u<<slot,{1,{{u,1}}});}return_card(w,t,id);}
 }
 if(has_role(c,163))p(w,"gv_核弹计数器新")++;
}
}
