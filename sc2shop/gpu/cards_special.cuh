#pragma once
#include "cards_primal.cuh"
#include "choices.cuh"
namespace tavern {
__device__ float Engine::card_value(int slot)const{
 float value=int(pos(w,"gv_献祭卡牌额外资源",slot));const auto& c=w.board[slot];for(int i=0;i<c.unit_count;i++)value+=economic(t,c.units[i]);return value;
}
__device__ void Engine::manufacture(int slot,int price,int product,int amount){if(unit_count(w.board[slot],U_Part)>=price){remove_unit(slot,U_Part,price);award(1u<<slot,{1,{{product,amount}}});}}
__device__ void Engine::special(int id,int slot,Event event){
 auto& c=w.board[slot];int k=event.kind,g=golden(c)?2:1;unsigned self=1u<<slot;
 switch(id){
 case 110:
  if(k==GAIN_SHADOW_ANY||k==ROUND_END){int n=0;for(int s=1;s<=7;s++)n+=live(w.board[s])&&bool(w.board[s].flags&PROJECTION);grant(slot,U_Part,n);}
  if(k==ROUND_END)for(int i=0;i<2;i++)manufacture(slot,4,U_ImmortalShadow,g);break;
 case 115:if(k==ROUND_END){int cost=g==2?1:3;if(w.player[P_MINERALS]>=cost){minerals(w,-cost);add_upgrade(slot,25);}}break;
 case 117:if(k==RAPID_SELF)award(self,{1,{{U_HellionTank2,g}}});else if(k==ROUND_END){int n=0;for(int s=1;s<=7;s++)if(live(w.board[s]))n+=unit_count(w.board[s],U_Reactor);award(self,{1,{{U_HellionTank2,n/(g==2?2:3)}}});}break;
 case 118:
  if(k==ENTER_PRE){auto& recorded=p(w,"gv_奖励触发器_死亡之握已经记录过首张卡牌");auto& race=p(w,"gv_奖励触发器_死亡之握已经记录的卡牌种族");if(!recorded){recorded=1;race=w.board[event.subject].race;}c.race=race;}
  else if(k==ROUND_END&&aura(118)==slot)for(int good=1;good<=8;good++){int id=w.shop[good];if(!id||field(t,id,RACE)!=c.race)continue;
   for(int j=0;j<field(t,id,UNITS);j++){int u=t.template_units[id*200+j];
    if(u==U_Reactor||u==U_TechLab||u==U_TechReactor){if(!unit_count(c,U_Reactor)&&!unit_count(c,U_TechLab)&&!unit_count(c,U_TechReactor))award(self,{1,{{u,1}}});}
    else if(!(t.unit_flags[u]&((1<<6)|(1<<8)))||u==U_VoidPylon)award(self,{1,{{u,g}}});
   }clear_good(w,t,good,true);
  }break;
 case 119:if(k==TAVERN_UPGRADE)for(int i=0;i<g;i++){int roach=unit_count(c,U_Roach)?U_Roach:unit_count(c,U_RoachCorpser)?U_RoachCorpser:0;if(roach&&unit_count(c,U_VoidRift2)){remove_unit(slot,roach);remove_unit(slot,U_VoidRift2);spawn({1,{{U_Brutalisk2,1}}},slot);}}break;
 case 122:if(k==ROUND_END){int n=0;for(int s=1;s<=7;s++)n+=live(w.board[s])&&bool(w.board[s].flags&PROJECTION);award(self,{1,{{U_Part,n}}});award(self,{1,{{U_Part,__popc(slots(0))+__popc(slots(4))}}});manufacture(slot,10,U_HybridGeneral,1);}break;
 case 123:
  if(k==SELF_ENTER){bool room=false;for(int s=9;s<15;s++)room|=!w.shop[s];if(room){int candidates[7];for(int j=0;j<7;j++){candidates[j]=154+j;int pick=bounded(w,j+1),old=candidates[pick];candidates[pick]=candidates[j];candidates[j]=old;}Choice& choice=new_choice();choice.return_unselected=0;for(int j=0;j<2;j++)choice_option(choice,{1,candidates[j],1,0,1,0,0,0});}}
  else if(k==ROUND_END)hatch(slot,{1,{{U_SwarmHostMP,g}}});break;
 case 124:if(k==RAPID_SELF)for(int good=9;good<15;good++){int id=w.shop[good];if(!id)continue;uint16_t candidates[200];int n=0;
   for(int j=0;j<field(t,id,UNITS);j++){int u=t.template_units[id*200+j],flags=t.unit_flags[u];if((flags&(1<<2))&&!(flags&((1<<6)|(1<<8))))candidates[n++]=u;}
   for(int j=0;j<g;j++)if(n)award(self,{1,{{candidates[bounded(w,n)],1}}});
  }break;
 case 125:if(k==SELF_UPGRADE){const int kinds[]={U_XelNagaConstruct2,U_AlarakChampion,U_HotSLeviathan,U_Malash,U_FenixClolarionCarrier};award(self,{1,{{kinds[bounded(w,5)],1}}});}break;
 case 126:if(k==ROUND_END){int best=0,value=-1;for(int s=1;s<=7;s++)if(slots(2)&(1u<<s)){int strength=powered(s);if(strength>value){best=s;value=strength;}}if(best)grant(best,U_ImmortalShakuras,2*g);}break;
 case 127:if(k==SELF_SELL_PRE){p(w,"gv_贪得无厌触发次数")++;w.player[P_SELECTED_CARD]=0;int tier=golden(*event.card)?4:2;prepare_discover(-1,tier,tier);Choice& choice=new_choice(C_GREEDY);for(int i=1;i<=5;i++){int id=take_discover(i);if(id)choice_option(choice,{2,id,0,1,1,0,0,0});}}break;
 case 128:if(k==SELF_SELL_POST){w.player[P_SELECTED_CARD]=0;Choice& choice=new_choice(C_SCORCHED_EARTH,slot);choice_option(choice,{0,1,0,0,1,golden(*event.card)?O_ONE:O_NONE,0,0});choice_option(choice,{0,0,0,0,1,0,0,0});}break;
 case 129:if(k==SPAWN_ANY)change_units(slot,U_Pygalisk,U_Ultralisk2,g);else if(k==ROUND_END)hatch(slot,{1,{{U_Pygalisk,g}}});break;
 case 130:if(k==ROUND_END&&__popc(slots())==7)warp({1,{{U_TempestPurifier,g}}});break;
 case 131:if(k==ENTER_PRE&&w.board[event.subject].race!=1)award(self,{1,{{U_Ravager2,g}}});else if(k==TAVERN_UPGRADE)remove_card(slot);break;
 case 132:if(k==ROUND_END){if(aura(132)==slot)award(self,{1,{{U_TechLab,2}}});if(labs()>=6)award(self,{1,{{U_ThorAP2,2}}});if(labs()>=12&&unit_count(c,U_ThorAP2)>=3){remove_unit(slot,U_ThorAP2,3);award(self,{1,{{U_OdinMK2,1}}});}}break;
 case 133:if(k==SELF_ENTER)for(int s=1;s<=7;s++)if(adjacent(slot)&(1u<<s))for(int j=0;j<2*g;j++){int low=0,high=0;float lo=INFINITY,hi=-INFINITY;
   for(int i=0;i<w.board[s].unit_count;i++){int u=w.board[s].units[i],flags=t.unit_flags[u];if((flags&(1<<2))&&!(flags&((1<<6)|(1<<8)))){float v=economic(t,u);if(v<lo){lo=v;low=u;}if(v>hi){hi=v;high=u;}}}if(low)change_units(s,low,high);
  }break;
 case 134:if(k==SELF_ENTER&&w.player[P_GAS]>=1){gas(w,-1);add_upgrade(slot,randint(w,2,40));}else if(k==ROUND_END){int best=0;float value=-INFINITY;for(int s=1;s<=7;s++)if(live(w.board[s])&&card_value(s)>value){best=s;value=card_value(s);}take_cards(best,self);}break;
 case 135:if(k==RAPID_SELF)award(self,{1,{{U_NovaSword,2*g}}});else if(k==MISSION_ANY)award(self,{1,{{U_NovaSword,g}}});else if(k==ROUND_END&&psionic_active(slot))change_addon(slot);break;
 case 153:if(k==ROUND_END)exchange(slot,U_Interceptor,U_Carrier2,8);break;
 case 162:if(k==TRIPLE_ANY&&!p(w,"gv_探机彩蛋")&&g==2){change_units(slot,U_Probe,U_Probe2);p(w,"gv_探机彩蛋")=1;}break;
 case 163:if(k==ROUND_START)remove_card(slot);break;
 case 169:if(k==SELF_ENTER||k==SELF_SELL_POST){unsigned mask=adjacent(slot,-1,true,false);if(mask)w.board[__ffs(mask)-1].unit_count=0;}break;
 }
}
}
