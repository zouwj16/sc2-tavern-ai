#pragma once
#include "cards_dark.cuh"
namespace tavern {
__device__ void Engine::primal(int id,int slot,Event event){
 auto& c=w.board[slot];int k=event.kind,g=golden(c)?2:1;unsigned self=1u<<slot;
 if(k==SELF_SELL_PRE&&(id==101||id==102||id==104||id==105)){
  unsigned mask=adjacent(slot,-1,false,true);
  if(mask){int s=__ffs(mask)-1,n=unit_count(*event.card,U_MatriarchDNAPickup),u=id==101?U_PrimalRoach:id==102?U_PrimalHydralisk:id==104?U_Ravasaur:U_HotSTorrasque2;
   award(mask,{1,{{u,n/(id==104?2:id==105?4:1)}}});if(w.board[s].subtype==2)award(mask,{1,{{U_MatriarchDNAPickup,n}}});
  }return;
 }
 switch(id){
 case 102:if(k==ROUND_END)award(self,{2,{{U_PrimalHydralisk,g},{U_MatriarchDNAPickup,2*g}}});break;
 case 103:
  if(k==ENTER_PRE)award(adjacent(slot,-1,false,true),{1,{{U_MatriarchDNAPickup,g}}});
  else if(k==ROUND_END&&w.player[P_MINERALS]>=1){int total=0;for(int s=1;s<=7;s++)if(live(w.board[s])){int n=unit_count(w.board[s],U_MatriarchDNAPickup);total+=n;remove_unit(s,U_MatriarchDNAPickup,n);}award(self,{1,{{U_PrimalMutalisk,total/2}}});}break;
 case 104:if(k==ROUND_END)award(self,{2,{{U_Ravasaur,g},{U_MatriarchDNAPickup,3*g}}});break;
 case 105:if(k==ROUND_END){award(self,{1,{{U_PrimalUltralisk,g}}});award(self,{1,{{U_MatriarchDNAPickup,(__popc(slots(3))+__popc(slots(4)))*g}}});}break;
 case 106:if(k==ROUND_END){int n=max(0,min(16*g,2*unit_count(c,U_MatriarchDNAPickup))-unit_count(c,U_RoachVile));award(self,{1,{{U_RoachVile,n}}});}break;
 case 107:
  if(k==ROUND_END)exchange(slot,U_MatriarchDNAPickup,U_MitosaurusB2,2);
  else if(k==SELL_PRE){bool found=false;for(int j=0;j<event.card->unit_count;j++){int flags=t.unit_flags[event.card->units[j]];found|=(flags&(1<<6))&&!(flags&(1<<14));}if(found)award(self,{1,{{U_MatriarchDNAPickup,3*g}}});}break;
 case 108:
  if(k==ROUND_END&&aura(108)==slot&&w.player[P_MINERALS]>=1){if(w.start_count<40){w.start_rewards[w.start_count++]={1,0,0,0,slot};p(w,"gv_玩家已经存在的回合开始奖励字符串数量")++;}award(self,{1,{{U_DehakaReviveCocoon,1}}});}
  else if(k==ROUND_START)remove_unit(slot,U_DehakaReviveCocoon,-1);
  else if(k==SELL_PRE&&unit_count(*event.card,U_MatriarchDNAPickup)>=3)award(self,{1,{{U_DehakaMirrorImage,2*g}}});break;
 }
}
}
