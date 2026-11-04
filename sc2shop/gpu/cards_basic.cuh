#pragma once
#include "cards_terran.cuh"
namespace tavern {
__device__ void Engine::basic(int id,int slot,Event event){
 Card& c=(event.kind==SELF_SELL_PRE||event.kind==SELF_SELL_POST)?*event.card:w.board[slot];
 int k=event.kind,g=golden(c)?2:1,n;unsigned self=1u<<slot;
 switch(id){
 case 23:if(k==ROUND_END&&slots(1))award(self,{1,{{U_Zergling,2*g}}});break;
 case 24:if(k==SELF_SELL_POST)spawn({1,{{U_Roach,2*g}}},slot);break;
 case 25:if(k==ROUND_END||k==SELF_SELL_PRE)hatch(slot,{1,{{U_Roach,g*(k==SELF_SELL_PRE?2:1)}}});break;
 case 26:if(k==SPAWN_ANY)award(self,{1,{{U_Marine,g}}});else if(k==ROUND_END&&__popc(slots(1))>=5)spawn({1,{{U_InfestedTerranCampaign,g}}},slot);break;
 case 27:if(k==SELF_SELL_POST)spawn({1,{{U_Hydralisk,3*g}}},slot);break;
 case 30:if(k==SELF_SELL_POST)spawn({1,{{U_Ultralisk2,g}}},slot);break;
 case 32:if(k==ROUND_END)hatch(slot,{1,{{U_Ravager,g}}});else if(k==TAVERN_UPGRADE)award(self,{1,{{U_Ravager,g}}});break;
 case 33:if(k==SELF_ENTER)hatch(slot,{1,{{U_LurkerMP,g}}});else if(k==ROUND_END&&__popc(slots(1))>=6)award(self,{1,{{U_LurkerMP,2*g}}});break;
 case 34:if(k==SELF_SELL_PRE)start_target({slot,T_HATCHERY_SALE,g==2,0});break;
 case 39:
  if(k==SELF_SELL_POST)spawn({1,{{U_BroodLord,2*g}}},slot);
  else if(k==ROUND_END)for(int u:{U_Mutalisk,U_PrimalFlyer,U_Corruptor})change_family(slot,u,U_BroodLord,g);break;
 case 42:if(k==SELF_ENTER)award(slots(1),{1,{{U_Corruptor,2*g}}});else if(k==ROUND_END)award(adjacent(slot,1),{1,{{U_PrimalFlyer,2*g}}});break;
 case 45:
  if(k==ENTER_POST)for(int i=0;i<g;i++){
   unsigned mask=0;for(int s=1;s<=7;s++)if(live(w.board[s])&&unit_count(w.board[s],U_Pylon))mask|=1u<<s;
   if(mask)change_units(pick_slot(w,mask),U_Pylon,U_VoidPylon);
  }break;
 case 46:if(k==SELF_SELL_PRE)for(int i=0;i<g;i++)receive_card(160);break;
 case 49:if(k==ROUND_END){n=mass_count(slot,3);for(int i=0;i<n;i++)award(self,{1,{{U_Zealot,2*g}}});mass_complete(slot,n);}break;
 case 51:if(k==SELF_ENTER)add_upgrade(slot,3);else if(k==VOID_PYLON_ANY&&aura(51)==slot)award(1u<<event.subject,{1,{{U_DarkTemplarShakuras,g==2?5:3}}});break;
 case 52:
  if(k==ROUND_END){warp({2,{{U_Zealot,1},{U_Stalker,2}}},g);n=mass_count(slot,4);for(int i=0;i<n;i++)warp({1,{{U_AdeptElite,g}}});mass_complete(slot,n);}break;
 case 55:if(k==WARP_ANY)award(self,{1,{{U_Stalker,g}}});else if(k==ROUND_END){n=mass_count(slot,4);for(int i=0;i<n;i++)award(self,{1,{{U_StalkerPurifier,g}}});mass_complete(slot,n);}break;
 case 56:
  if(k==SELF_ENTER)warp({1,{{U_Archon2,g}}});
  else if(k==ROUND_END){n=mass_count(slot,5);for(int i=0;i<n;i++)warp({1,{{U_Archon2,g}}});mass_complete(slot,n);if(psionic_active(slot))warp({1,{{U_Archon2,g}}});}break;
 case 58:if(k==ROUND_END){award(self,{1,{{U_SentryPurifier,g}}});warp({1,{{U_Reaver,g}}});if(__popc(slots(2))>=6)award(self,{1,{{U_Colossus2,g}}});}break;
 case 62:
  if(k==ROUND_END){n=mass_count(slot,5);for(int i=0;i<n;i++)award(self,{1,{{U_Scout,g}}});mass_complete(slot,n);n=mass_count(slot,7);for(int i=0;i<n;i++)award(self,{1,{{U_Tempest2,g}}});mass_complete(slot,n);}break;
 case 63:if(k==ROUND_END){award(self,{1,{{U_Pylon,g}}});n=mass_count(slot,7);for(int i=0;i<n;i++)warp({2,{{U_VoidRay,g},{U_Phoenix,g}}});mass_complete(slot,n);}break;
 case 65:if(k==ROUND_END&&__popc(slots(2))>=5)award(self,{1,{{U_ImmortalAiur,g}}});break;
 case 68:if(k==SELF_SELL_PRE)refreshes(w,g);break;
 case 90:if(k==ROUND_END)award(adjacent(slot),{1,{{U_TaurenSpaceMarine,g}}});break;
 case 91:if(k==ROUND_END)award(adjacent(slot),{1,{{U_FactoryFlying,2*g}}});break;
 case 93:if(k==ROUND_END&&!slots(0))award(self,{1,{{U_MengskThor2,g}}});break;
 case 95:if(k==DARK_SELF)award(self,{1,{{U_PrisonZealot,g}}});break;
 case 96:if(k==DARK_SELF)award(self,{1,{{U_DarkTemplarTaldarim,g}}});else if(k==ROUND_END&&c.custom[21]>=8)award(self,{1,{{U_ImmortalTaldarim,g}}});break;
 case 100:if(k==DARK_SELF)award(self,{1,{{U_VoidRayTaldarim,g}}});break;
 case 121:if(k==SELF_ENTER)add_upgrade(slot,2);else if(k==ROUND_END){n=mass_count(slot,5);for(int i=0;i<n;i++)award(self,{1,{{U_ZealotAiur,3*g}}});mass_complete(slot,n);}break;
 }
}
}
