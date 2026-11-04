#pragma once
#include "card_variants.cuh"
namespace tavern {
__device__ void Engine::dispatch(int id,int slot,Event event){
 switch(DISPATCH_FAMILY[id]){
 case 1:terran(id,slot,event);break;case 2:basic(id,slot,event);break;
 case 3:zerg(id,slot,event);break;case 4:protoss(id,slot,event);break;
 case 5:dark(id,slot,event);break;case 6:primal(id,slot,event);break;
 case 7:special(id,slot,event);break;case 8:champions(id,slot,event);break;
 case 9:if(id==86||id==137||id==140||id==143||id==146)variants(id,slot,event);break;
 case 10:
  if(id==72){if(event.kind==SELF_SELL_PRE)start_target({slot,T_SWAP_ON_SALE,0,0});}
  else if(event.kind==SELF_ENTER){int kind=id==70?T_REMOVE_UPGRADE:id==89?T_NAGITO_FIRST:id==109?T_CHANGE_RACE:id==111?T_SPREAD_SHADOW:id==112?T_NARUD:T_SHADOW_FUSION;
   if(id==89){p(w,"gv_狛枝凪斗卡牌索引")=slot;p(w,"gv_狛枝凪斗效果第1次应用卡索引")=0;w.nagito_first=0;}
   start_target({slot,kind,id==70&&golden(w.board[slot]),0});
  }break;
 }
}
__device__ void Engine::custom_event(int slot,Event event){
 if(w.board[slot].behavior==OUTLAW){outlaw_event(slot,event);return;}
 if(event.kind!=ROUND_END)return;auto& c=w.board[slot];
 if(c.behavior==INFECTED&&c.unit_count){
  for(int attempt=0;attempt<100;attempt++){int u=c.units[bounded(w,c.unit_count)];if(!(t.unit_flags[u]&(1<<8))){if(attempt<99)spawn_callback({1,{{u,1}}},slot);break;}}
 }else if(c.behavior==FACTORY){
  grant(slot,U_Part,2*labs());const int prices[]={70,45,30,15};
  const Batch products[]={{1,{{U_SJHyperion,1}}},{2,{{U_Battlecruiser2,6},{U_VikingFighter,8}}},{2,{{U_ThorAP2,3},{U_WarHound,4}}},{2,{{U_SiegeTank,2},{U_Goliath,3}}}};
  for(int i=0;i<4;i++)if(unit_count(c,U_Part)>=prices[i]){remove_unit(slot,U_Part,prices[i]);for(int j=0;j<products[i].count;j++)for(int n=0;n<products[i].units[j].count;n++)grant(slot,products[i].units[j].id,1);}
 }
}
__device__ __noinline__ void Engine::emit(Event event,unsigned mask){
 bool own_sale=event.kind==SELF_SELL_PRE||event.kind==SELF_SELL_POST;
 for(int slot=1;slot<=7;slot++)if(mask&(1u<<slot)){
  Card* card=own_sale?event.card:&w.board[slot];
  if(live(*card)){
   if(event.kind==ROUND_END&&(card->flags&PROJECTION))projection_round(slot);
   if(card->behavior==MINER){if(event.kind==ROUND_START)minerals(w,1);}
   else if(card->behavior==EGG){if(event.kind==ROUND_START)hatch_egg(slot);}
   else if(card->behavior==INFECTED||card->behavior==FACTORY||card->behavior==OUTLAW)custom_event(slot,event);
   else if(card->behavior==NORMAL){
    Role* previous=active_role;int previous_index=active_role_index,instance=card->instance_id,count=card->role_count;
    Role roles[4];for(int i=0;i<count;i++)roles[i]=card->roles[i];
    for(int i=0;i<count;i++){
     active_role=&roles[i];active_role_index=i;int id=roles[i].template_id;
     if(t.subscriptions[id]&(uint64_t(1)<<(event.kind-1)))dispatch(id,slot,event);
     if(card->behavior!=NORMAL||(!own_sale&&(!w.board[slot].present||w.board[slot].instance_id!=instance)))break;
    }
    active_role=previous;active_role_index=previous_index;
   }
   if(event.kind==ROUND_END&&w.board[slot].present){
    if(w.board[slot].artanis_guard)grant(slot,U_ZealotAiur2,2);
    int warps=w.board[slot].war_pig_warps;for(int i=0;i<warps;i++)warp({1,{{U_WarPig,1}}});
   }
  }
  if(event.kind==ROUND_END)round_production(slot);
 }
 clear_aux();
}
}
