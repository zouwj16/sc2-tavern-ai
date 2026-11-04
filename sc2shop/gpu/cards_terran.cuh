#pragma once
#include "mechanics.cuh"
namespace tavern {
__device__ int pick_slot(World& w,unsigned mask){int n=bounded(w,__popc(mask));while(n--)mask&=mask-1;return __ffs(mask)-1;}

__device__ void Engine::terran(int id,int slot,Event event){
 auto& c=w.board[slot];int k=event.kind,g=golden(c)?2:1;unsigned self=1u<<slot;
 switch(id){
 case 1:
  if(k==ENTER_PRE){c.custom[7]++;if(c.custom[7]==2){emit({MISSION_SELF,slot,nullptr},self);emit({MISSION_ANY,slot,nullptr});emit({MISSION_AFTER,slot,nullptr},self);}}
  else if(k==MISSION_SELF&&c.custom[7]==2)w.player[P_MINERALS]+=g;
  break;
 case 2:
  if(k==RAPID_SELF)award(self,{1,{{U_Marine,4*g}}});
  else if(k==SELF_SELL_POST){unsigned m=adjacent(slot,-1,false,true);if(m)change_addon(__ffs(m)-1);}
  break;
 case 3:
  if(k==REFRESH_PRE)mission(slot,8,5);else if(k==MISSION_SELF)discover_tier(w.player[P_TIER]);break;
 case 4:
  if(k==RAPID_SELF)award(self,{1,{{U_HellionTank,3*g}}});
  else if(k==ROUND_END&&labs()>=2)elite(self,U_HellionTank,g);
  else if(k==TAVERN_UPGRADE)change_addon(slot);break;
 case 5:
  if(k==SELF_ENTER){unsigned m=adjacent(slot,0);for(int s=1;s<=7;s++)if(m&(1u<<s)){
   auto& donor=w.board[s];uint16_t stolen[200];int n=0;
   for(int i=0;i<donor.unit_count;i++)if((i+1)%3!=1&&!(t.unit_flags[donor.units[i]]&(1<<8)))stolen[n++]=donor.units[i];
   for(int i=0;i<n;i++){remove_unit(s,stolen[i]);grant(slot,stolen[i],1);}
  }}break;
 case 6:
  if(k==SELF_ENTER){unsigned m=adjacent(slot,0);for(int s=1;s<=7;s++)if(m&(1u<<s))change_addon(s);}break;
 case 7:
  if(k==RAPID_SELF)award(self,{1,{{U_Marauder,3*g}}});else if(k==ROUND_END&&psionic_active(slot))award(self,{1,{{U_GhostLaserLines,g}}});break;
 case 8:
  if(k==ENTER_PRE)award(self,{1,{{U_Vulture,g}}});
  else if(k==ROUND_END&&aura(8)==slot){int n=min(unit_count(c,U_Vulture),2000-w.temporary_count);for(int i=0;i<n;i++)w.temporary_units[w.temporary_count++]=U_SpiderMine2;p(w,"gv_玩家利用的临时卡牌数量")=max(0,(w.temporary_count-1)/200);}break;
 case 9:
  if(k==SELF_ENTER){unsigned m=adjacent(slot,0);for(int s=1;s<=7;s++)if(m&(1u<<s))change_addon(s);}
  else if(k==REFRESH_PRE)mission(slot,9,2);
  else if(k==MISSION_SELF&&c.custom[9]==2)w.player[P_TAVERN_COST]=fmaxf(0,w.player[P_TAVERN_COST]-g);
  else if(k==ROUND_END)c.custom[9]=0;break;
 case 10:
  if(k==RAPID_SELF)award(self,{1,{{U_Cyclone,2*g}}});
  else if(k==ENTER_PRE&&w.board[event.subject].race==0)mission(slot,10,3);
  else if(k==MISSION_SELF&&c.custom[10]==3){unsigned m=adjacent(slot,0);for(int s=1;s<=7;s++)if(m&(1u<<s))change_addon(s,U_TechReactor);}break;
 case 11:
  if(k==RAPID_SELF)award(self,{1,{{U_Goliath,3*g}}});else if(k==ROUND_END&&labs()>=4)award(self,{1,{{U_SiegeTank,g}}});break;
 case 12:
  if(k==RAPID_SELF)award(self,{1,{{U_VikingFighter,3*g}}});else if(k==MISSION_ANY)award(self,{1,{{U_Liberator,g}}});break;
 case 13:
  if(k==RAPID_SELF)award(self,{1,{{U_VikingAssault,3*g}}});
  else if(k==ROUND_END){if(labs()>=3)award(self,{1,{{U_WarHound,g}}});if(labs()>=5)award(self,{1,{{U_WarHound,g}}});}break;
 case 14:
  if(k==ENTER_PRE)award(self,{1,{{U_Wraith,g}}});
  else if(k==RAPID_SELF)change_family(slot,U_Wraith,U_MengskWraith,2*g);
  else if(k==ROUND_END&&psionic_active(slot))award(self,{1,{{U_DuskWing,g}}});break;
 case 15:
  if(k==ROUND_END){unsigned m=0;for(int s=1;s<=7;s++)if(live(w.board[s])&&w.board[s].race==0&&unit_count(w.board[s],U_Reactor))m|=1u<<s;
   award(m,{1,{{U_Marine,2*g}}});award(adjacent(slot,0),{1,{{U_Marine,2*g}}});}break;
 case 16:
  if(k==SELF_ENTER){unsigned m=adjacent(slot,0,true,false);if(m)change_addon(__ffs(m)-1,U_TechReactor);}
  else if(k==RAPID_SELF){elite(adjacent(slot),U_Goliath,3*g);elite(adjacent(slot),U_VikingAssault,3*g);}break;
 case 17:
  if(k==ROUND_END){unsigned m=slots();for(int s=1;s<=7;s++)if(m&(1u<<s)){elite(1u<<s,U_Marine,g==2?5:3);elite(1u<<s,U_Marauder,g==2?5:3);}}break;
 case 18:
  if(k==RAPID_SELF)award(self,{1,{{U_ThorAP2,g}}});
  else if(k==ROUND_END){int n=labs()*g;for(int j=0;j<n;j++){
   unsigned tanks=0,hounds=0;for(int s=1;s<=7;s++)if(live(w.board[s])){if(unit_count(w.board[s],U_SiegeTank))tanks|=1u<<s;if(unit_count(w.board[s],U_WarHound))hounds|=1u<<s;}
   bool first=curand_uniform(&w.rng)<=.5f;int kind=(first?tanks:!hounds)?U_SiegeTank:U_WarHound;
   unsigned m=kind==U_SiegeTank?tanks:hounds;if(m)elite(1u<<pick_slot(w,m),kind,1);
  }}break;
 case 19:
  if(k==SELF_ENTER){unsigned m=adjacent(slot);for(int s=1;s<=7;s++)if(m&(1u<<s)){
   int value=unit_count(w.board[s],U_Marine)+2*unit_count(w.board[s],U_WarPig);
   if(value>=5){remove_unit(s,U_Marine,-1);remove_unit(s,U_WarPig,-1);award(1u<<s,{2,{{U_Marine,value%5},{U_TaurenSpaceMarine,value/5}}});}
  }}break;
 case 20:if(k==ADDON_ANY)award(1u<<event.subject,{1,{{U_RaynorCommando,g}}});break;
 case 21:
  if(k==ENTER_PRE||k==SELL_POST)mission(slot,12,6);
  else if(k==MISSION_SELF&&c.custom[12]==6){award(self,{1,{{U_Battlecruiser2,1}}});c.custom[12]=0;}
  else if(k==ROUND_END&&labs()>=4)award(self,{1,{{U_DuskWing,3*g}}});break;
 case 22:
  if(k==ROUND_END){unsigned m=slots();for(int s=1;s<=7;s++)if(m&(1u<<s))change_units(s,U_WarPig,U_MengskMarauder,g);}
  else if(k==SELL_PRE&&event.card->race==0&&aura(22)==slot&&p(w,"gv_沃菲尔德触发次数")<g){
   uint16_t units[200];int n=0;for(int j=0;j<event.card->unit_count;j++){int u=event.card->units[j];if(!(t.unit_flags[u]&(1<<8)))units[n++]=u;}
   for(int j=0;j<n;j++)grant(slot,units[j],1);if(n)p(w,"gv_沃菲尔德触发次数")++;
  }break;
 }
}
}
