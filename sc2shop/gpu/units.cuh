#pragma once
#include "engine.cuh"
namespace tavern {
__device__ void Engine::sacrifice(int slot){
 auto& c=w.board[slot];int highest=-1;float value=0;
 for(int i=0;i<c.unit_count;i++){
  int u=c.units[i];float cost=economic(t,u)+t.terrazine[u];
  if(u!=U_Medivac&&cost>value){highest=i;value=cost;}
 }
 if(highest<0)return;
 float resources=0,life=0;
 for(int i=0;i<c.unit_count;i++)if(i!=highest&&!(t.unit_flags[c.units[i]]&(1<<8))){
  int u=c.units[i];resources+=economic(t,u);life+=1.5f*(t.unit_values[u*4+2]+t.unit_values[u*4+3]);
 }
 if(life<=0)return;
 c.units[0]=c.units[highest];c.unit_count=1;
 auto& old=pos(w,"gv_献祭卡牌额外资源",slot);auto& hp=pos(w,"gv_献祭生命值",slot);
 if(old==0){old=resources;hp=life;}else{old=old>500000?500000:old+resources;hp=hp>500000?500000:hp+life;}
}
__device__ int Engine::grant(int slot,int unit,int count){
 if(!unit||count==0||count< -1)return 0;
 auto& c=w.board[slot];count=count==-1?200-c.unit_count:min(count,200-c.unit_count);
 for(int i=0;i<count;i++)c.units[c.unit_count++]=unit;
 if(count>0){
  if(has_upgrade(c,1))sacrifice(slot);
  if(unit==U_Pylon||unit==U_VoidPylon){
   bool any=!pos(w,"gv_StopAnyPylonEffect",slot),special=any&&unit==U_VoidPylon&&!pos(w,"gv_StopVoidPylonEffect",slot);
   if(any){pos(w,"gv_StopAnyPylonEffect",slot)=1;if(special)pos(w,"gv_StopVoidPylonEffect",slot)=1;
    emit({PYLON_SELF,slot,nullptr},1u<<slot);emit({PYLON_ANY,slot,nullptr});}
   if(special)emit({VOID_PYLON_ANY,slot,nullptr});
  }
 }return max(0,count);
}
__device__ void Engine::award(unsigned mask,Batch batch){
 for(int slot=1;slot<=7;slot++)if(mask&(1u<<slot))for(int j=0;j<batch.count;j++)
  for(int k=0;k<batch.units[j].count;k++)grant(slot,batch.units[j].id,1);
 clear_aux();
}
__device__ bool Engine::upgrade_eligible(const Card& c,int upgrade)const{
 if(!t.upgrade_definitions[upgrade*2+1])return true;
 int buff=t.upgrade_definitions[upgrade*2];
 for(int i=0;i<c.upgrade_count;i++)if(t.upgrade_definitions[c.upgrades[i]*2]==buff)return false;return true;
}
__device__ bool Engine::add_upgrade(int slot,int upgrade,bool trigger){
 auto& c=w.board[slot];if(!upgrade||c.upgrade_count>=w.player[P_UPGRADE_CAP]||!upgrade_eligible(c,upgrade))return false;
 c.upgrades[c.upgrade_count++]=upgrade;w.upgrade_counts[upgrade]++;
 switch(upgrade){
 case 1:sacrifice(slot);break;
 case 15:grant(slot,U_Pylon,3);grant(slot,U_HighTemplar,1);break;
 case 25:c.flags|=GOLD;c.identity=5;c.behavior=MINER;c.war_pig_warps=0;c.dark_container=0;break;
 case 26:for(int i=0;i<w.player[P_TIER]+3;i++)grant(slot,U_RavenRepairDrone,1);break;
 case 38:{int n=max(0,5-unit_count(c,U_MatriarchDNAPickup));for(int i=0;i<n;i++)grant(slot,U_MatriarchDNAPickup,1);break;}
 }
 clear_aux();if(trigger){p(w,"gv_玩家上一次添加的卡牌升级")=upgrade;emit({SELF_UPGRADE,slot,nullptr},1u<<slot);}return true;
}
__device__ int Engine::remove_unit(int slot,int kind,int count){
 auto& c=w.board[slot];int keep=0,removed=0;
 for(int i=0;i<c.unit_count;i++){int id=c.units[i];if(id==kind&&(count<0||removed<count))removed++;else c.units[keep++]=id;}
 c.unit_count=keep;return removed;
}
__device__ int Engine::change_units(int slot,int original,int replacement,int count){
 auto& c=w.board[slot];int changed=0;
 for(int i=0;i<c.unit_count;i++)if(same_units(t,c.units[i],original)){c.units[i]=replacement;changed++;if(count>=0&&changed>=count)break;}
 if(changed&&has_upgrade(c,1))sacrifice(slot);return changed;
}
__device__ int Engine::change_family(int slot,int original,int replacement,int count){
 auto& c=w.board[slot];uint16_t before[200];int n=c.unit_count;for(int i=0;i<n;i++)before[i]=c.units[i];
 int changed=0;for(int i=0;i<n;i++){
  if(count>=0&&changed>=count)break;int unit=before[i],elite=t.elite[original];
  if(same_units(t,unit,original)||(elite&&unit==elite&&replacement!=elite)){
   int target=unit==elite&&t.elite[replacement]?t.elite[replacement]:replacement;
   changed+=change_units(slot,unit,target);
  }
 }return changed;
}
__device__ void Engine::elite(unsigned mask,int kind,int count){
 for(int s=1;s<=7;s++)if(mask&(1u<<s)){
  auto& c=w.board[s];uint16_t candidates[200];int n=0;
  for(int i=0;i<c.unit_count;i++){int id=c.units[i];if(t.elite[id]&&(kind==0||same_units(t,id,kind)))candidates[n++]=id;}
  if(count>=0)n=min(n,count);for(int i=0;i<n;i++)change_units(s,candidates[i],t.elite[candidates[i]]);
 }
}
__device__ void Engine::exchange(int slot,int original,int replacement,int ratio){
 auto& c=w.board[slot];int count=unit_count(c,original),i=0;
 while(i<c.unit_count){if(c.units[i]==original)c.units[i]=c.units[--c.unit_count];else i++;}
 for(int j=0;j<count%ratio;j++)c.units[c.unit_count++]=original;
 for(int j=0;j<count/ratio;j++)c.units[c.unit_count++]=replacement;
}
__device__ void Engine::fix_addons(int slot){
 auto& c=w.board[slot];int cap=c.template_id==-1?200:1,kept=0;
 const int kinds[]={U_HiveMindEmulator,U_TechReactor,U_TechLab,U_Reactor};
 for(int kind:kinds){int i=0;while(i<c.unit_count){if(c.units[i]!=kind)i++;else if(kept<cap){kept++;i++;}else c.units[i]=c.units[--c.unit_count];}}
}
__device__ void Engine::addon_counts(int counts[8][3]){
 for(int s=0;s<8;s++)for(int k=0;k<3;k++)counts[s][k]=0;
 for(int s=1;s<=7;s++)if(live(w.board[s])){
  auto& c=w.board[s];for(int i=0;i<c.unit_count;i++){int u=c.units[i];if(u==U_Reactor)counts[s][0]++;else if(u==U_TechLab)counts[s][1]++;else if(u==U_TechReactor){counts[s][1]++;counts[s][2]++;}}
 }
 for(int s=1;s<=7;s++)if(live(w.board[s])&&counts[s][2])for(int i=1;i<=7;i++)if(adjacent(s)&(1u<<i)){counts[i][0]=max(1,counts[s][0]);counts[i][1]=max(1,counts[s][1]);}
 p(w,"gv_是否需要重载挂件")=0;
}
__device__ int Engine::labs()const{
 int count=0;for(int s=1;s<=7;s++)if(live(w.board[s]))count+=unit_count(w.board[s],U_TechLab)+unit_count(w.board[s],U_TechReactor);return count;
}
__device__ void Engine::change_addon(int slot,int replacement,bool force){
 auto& c=w.board[slot];for(int i=0;i<c.unit_count;i++){
  int id=c.units[i];if(id!=U_Reactor&&id!=U_TechLab&&!(force&&id==U_TechReactor))continue;
  int target=replacement?replacement:id==U_Reactor?U_TechLab:U_Reactor;
  if(target!=id){c.units[i]=target;p(w,"gv_是否需要重载挂件")=1;emit({ADDON_SELF,slot,nullptr},1u<<slot);emit({ADDON_ANY,slot,nullptr});rapid(slot);break;}
 }
}
__device__ void Engine::rapid(int slot){
 emit({RAPID_SELF,slot,nullptr},1u<<slot);auto& c=w.board[slot];
 if(!c.present||c.behavior!=NORMAL)return;
 for(int i=0;i<c.role_count;i++){
  int id=c.roles[i].template_id;
  if(id==2||id==4||id==7||id==10||id==11||id==12||id==13||id==14||id==16||id==18||id==117||id==124||id==135||(id==140&&c.roles[i].variant_count)){
   emit({RAPID_ANY,slot,nullptr});break;
  }
 }
}
__device__ void Engine::mission(int slot,int index,int threshold){
 auto& c=w.board[slot];c.custom[index]++;
 if(c.custom[index]==threshold&&p(w,"gv_玩家正在出售的卡牌")!=slot){
  int n=index==12&&golden(c)?2:1;
  for(int i=0;i<n;i++){emit({MISSION_SELF,slot,nullptr},1u<<slot);emit({MISSION_ANY,slot,nullptr});}
  for(int i=0;i<n;i++)emit({MISSION_AFTER,slot,nullptr},1u<<slot);
 }
}
}
