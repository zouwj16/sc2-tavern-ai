#pragma once
#include "cards_basic.cuh"
namespace tavern {
__device__ void Engine::random_elite(int slot,int required,int excluded){
 auto& c=w.board[slot];uint16_t candidates[200];int n=0;
 for(int i=0;i<c.unit_count;i++){
  int id=c.units[i],flags=t.unit_flags[id];
  if(t.elite[id]&&(!required||(flags&required))&&!(flags&excluded))candidates[n++]=id;
 }
 if(n){int id=candidates[bounded(w,n)];change_units(slot,id,t.elite[id]);}
}
__device__ void Engine::zerg(int id,int slot,Event event){
 Card& c=w.board[slot];int k=event.kind,g=golden(c)?2:1;unsigned self=1u<<slot;
 switch(id){
 case 28:
  if(k==ROUND_END){if(c.unit_count>=20)hatch_bulk(slot,g==2?U_BanelingElite:U_Baneling,2,true);if(g==2)change_family(slot,U_Zergling,U_Baneling);}
  else if(k==SELL_PRE&&aura(28)==slot){int first=0;for(int s=1;s<=7;s++)if(live(w.board[s])&&has_role(w.board[s],28)){first=s;break;}
   uint16_t before[200];int n=event.card->unit_count;for(int i=0;i<n;i++)before[i]=event.card->units[i];
   for(int i=0;i<n;i++)if(before[i]==U_Zergling||before[i]==U_HotSSwarmling)grant(first,before[i],1);
  }break;
 case 29:
  if(k==ROUND_START)spawn({2,{{U_Roach,g},{U_Hydralisk,g}}},slot);
  else if(k==ROUND_END&&psionic_active(slot)){
   auto& remaining=p(w,"gv_虫后蟑螂变化总数");remaining=15*g;
   for(int s=1;s<=7;s++)if(live(w.board[s])){
    auto& other=w.board[s];int roaches=unit_count(other,U_Roach)+unit_count(other,U_RoachCorpser),hydras=unit_count(other,U_Hydralisk)+unit_count(other,U_HunterKiller);
    int n=min(abs(roaches-hydras),int(remaining));award(1u<<s,{1,{{roaches>hydras?U_Hydralisk:U_Roach,n}}});remaining-=n;
   }
  }break;
 case 31:
  if(k==ENTER_PRE&&w.board[event.subject].race==1)award(self,{1,{{U_Mutalisk,g}}});
  else if(k==SELF_SELL_PRE){auto& sold=*event.card;int value=unit_count(sold,U_Mutalisk)+2*unit_count(sold,U_MutaliskViper);hatch_bulk(slot,U_Mutalisk,min(value/2,golden(sold)?20:10),false,true);}break;
 case 35:
  if(k==ROUND_END){int ordinary=0,elites=0;for(int s=1;s<=7;s++)if(live(w.board[s])){
   int n=min(2*g,unit_count(w.board[s],U_WarPig)),m=min(2*g-n,unit_count(w.board[s],U_Marine));
   remove_unit(s,U_WarPig,n);remove_unit(s,U_Marine,m);elites+=n;ordinary+=m;
  }if(ordinary||elites)spawn_callback({2,{{U_InfestedTerranCampaign,ordinary},{U_InfestedTerranCampaignElite,elites}}},slot);}break;
 case 36:
  if(k==ROUND_END){hatch(slot,{1,{{U_HunterKiller,g}}});if(__popc(slots(1))>=6){unsigned mask=0;for(int s=1;s<=7;s++)if(live(w.board[s])&&w.board[s].tier>=2&&w.board[s].tier<=(g==2?3:2))mask|=1u<<s;take_cards(slot,mask);}}break;
 case 37:
  if(k==ROUND_END){bool neighbor=adjacent(slot,1);int n=(neighbor?2:3)*g;unsigned targets=neighbor?ensure_egg():self;const int kinds[]={U_Corruptor,U_PrimalFlyer,U_Mutalisk};
   for(int i=0;i<n;i++)award(targets,{1,{{kinds[bounded(w,3)],1}}});
   if(neighbor){emit({SPAWN_SELF,slot,nullptr},self);emit({SPAWN_ANY,slot,nullptr});}
  }break;
 case 38:
  if(k==ROUND_END){hatch(slot,{1,{{U_MutaliskViper,g}}});if(__popc(slots(1))>=3)for(int s=1;s<=7;s++)if(live(w.board[s]))for(int j=0;j<g;j++)random_elite(s,1<<12,1<<5);if(psionic_active(slot))award(self,{1,{{U_Viper,g}}});}break;
 case 40:
  if(k==SELF_ENTER){unsigned mask=adjacent(slot);for(int s=1;s<=7;s++)if(mask&(1u<<s))change_family(s,U_Roach,U_Brutalisk2,g);}
  else if(k==ROUND_END&&__popc(slots(1))>=5)for(int s=1;s<=7;s++)if(live(w.board[s]))for(int i=0;i<2*g;i++)random_elite(s,1<<2,1<<5);break;
 case 41:
  if(k==ROUND_END){if(__popc(slots(1))>=4)spawn({1,{{U_Ultralisk2,g}}},slot);
   if(__popc(slots(1))>=6){award(self,{1,{{U_Queen,3*g}}});for(int i=0;i<g;i++){
    random_elite(slot,1<<5);
   }}
  }break;
 case 43:
  if(k==ENTER_PRE&&aura(43)==slot){auto& entering=w.board[event.subject];
   if(entering.tier<=5&&entering.race!=1&&entering.unit_count&&entering.identity!=3){
    auto& result=p(w,"gv_斯托科夫结果");result++;bool gold=false;
    for(int s=1;s<=7;s++)gold|=live(w.board[s])&&golden(w.board[s])&&w.board[s].template_id==43;
    if(gold||int(result)%2==0){uint16_t units[200];int n=0;
     for(int j=0;j<entering.unit_count;j++){int u=entering.units[j];if(!(t.unit_flags[u]&((1<<6)|(1<<8))))units[n++]=u;}
     unsigned eggs=n?ensure_egg():0;eggs&=-eggs;
     if(eggs){int egg=__ffs(eggs)-1;for(int j=0;j<n;j++)grant(egg,units[j],1);}
     emit({SPAWN_SELF,slot,nullptr},self);emit({SPAWN_ANY,slot,nullptr});
    }
   }
  }break;
 }
}
}
