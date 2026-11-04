#pragma once
#include "cards_zerg.cuh"
namespace tavern {
__device__ void Engine::finish_warp(const int* targets,const int* kinds,int count,int origin){
 unsigned mask=0;for(int i=0;i<count;i++){grant(targets[i],kinds[i],1);mask|=1u<<targets[i];}
 for(int s=1;s<=7;s++)if(mask&(1u<<s))emit({WARP_SELF,s,nullptr},1u<<s);
 if(mask)emit({WARP_ANY,origin,nullptr});
}
__device__ void Engine::protoss(int id,int slot,Event event){
 auto& c=w.board[slot];int k=event.kind,g=golden(c)?2:1,n;unsigned self=1u<<slot;
 switch(id){
 case 47:if(k==TAVERN_UPGRADE)award(self,{1,{{U_Pylon,g}}});break;
 case 48:if(k==ROUND_END){if(psionic_active(slot))grant(slot,U_VoidPylon,g);if(c.unit_count==200)c.behavior=INERT;}break;
 case 50:if(k==ROUND_END)award(self,{1,{{U_Part,2*g}}});else if(k==SELF_SELL_PRE){int count=unit_count(*event.card,U_Part);warp({1,{{U_Dragoon,count}}});}break;
 case 53:
  if(k==SELF_ENTER)for(int s=1;s<=7;s++)if(slots(2)&(1u<<s)){
   auto& other=w.board[s];uint16_t before[200];int count=other.unit_count,changed=0;for(int i=0;i<count;i++)before[i]=other.units[i];
   for(int i=0;i<count;i++){int u=before[i],flags=t.unit_flags[u];if(flags&(1<<2)){
    change_units(s,u,(flags&(1<<6))?U_ImmortalAiur:(flags&(1<<13))?U_ImmortalShakuras:U_Immortal);
    if(++changed>=2*g)break;
   }}
  }break;
 case 54:if(k==SELF_ENTER)start_target({slot,T_ADD_PYLONS,0,0});break;
 case 57:
  if(k==ROUND_END){int targets[3]={slot,slot-1,slot+1},budget=6*g;
   for(int j=0;j<3;j++){int s=targets[j];if(s<1||s>7||!live(w.board[s]))continue;
    auto& other=w.board[s];uint16_t before[200];int count=other.unit_count;for(int i=0;i<count;i++)before[i]=other.units[i];
    for(int i=0;i<count&&budget;i++){int u=before[i],replacement=(u==U_Zealot||u==U_Adept)?U_ZealotAiur:(u==U_ZealotPurifier||u==U_AdeptElite)?U_ZealotAiur2:0;if(replacement){change_units(s,u,replacement);budget--;}}
   }
   n=mass_count(slot,4);for(int i=0;i<n;i++)award(self,{1,{{U_Dragoon,2*g}}});mass_complete(slot,n);
  }break;
 case 59:
  if(k==ROUND_END){int repetitions=0;unsigned zerg=slots(1);
   if(zerg){int s=__ffs(zerg)-1;float value=int(pos(w,"gv_献祭卡牌额外资源",s));for(int j=0;j<w.board[s].unit_count;j++)value+=economic(t,w.board[s].units[j]);repetitions=int(value)/1000+1;remove_card(s);}
   unsigned candidates=slots(2);for(int s=1;s<=7;s++)if((candidates&(1u<<s))&&has_role(w.board[s],48)){candidates=1u<<s;break;}
   if(candidates)for(int r=0;r<repetitions;r++){
    int targets[6],kinds[6],count=0;for(int u:{U_Roach,U_Pylon})for(int j=0;j<(g==2?3:2);j++){targets[count]=pick_slot(w,candidates);kinds[count++]=u;}
    finish_warp(targets,kinds,count,slot);
   }
  }break;
 case 60:
  if(k==ROUND_END){n=min(2,powered(slot)/6);for(int i=0;i<n;i++)for(int s=1;s<=7;s++)if(live(w.board[s]))for(int j=0;j<g;j++)random_elite(s,0,1<<5);
   if(__popc(slots(2))>=6&&aura(60)==slot){if(c.unit_count==200)return;
    for(int s=1;s<=7;s++)if(s!=slot&&(slots(2)&(1u<<s))){uint16_t units[200];int count=0;
     for(int i=0;i<w.board[s].unit_count;i++){int u=w.board[s].units[i];if(t.unit_flags[u]&(1<<13))units[count++]=u;}
     for(int i=0;i<count;i++){grant(slot,units[i],1);remove_unit(s,units[i]);if(c.unit_count==200)return;}
    }
   }
  }break;
 case 61:
  if(k==SELF_ENTER||k==ROUND_END){if(k==SELF_ENTER)add_upgrade(slot,3);
   for(int s=1;s<=7;s++)if(live(w.board[s])&&unit_count(w.board[s],U_VoidPylon))for(int j=0;j<g;j++){
    int best=0;float value=-1;for(int i=0;i<w.board[s].unit_count;i++){int u=w.board[s].units[i];if(t.elite[u]&&economic(t,u)>=value){best=u;value=economic(t,u);}}
    if(best)change_units(s,best,t.elite[best]);
   }
  }break;
 case 64:if(k==ROUND_END){award(self,{1,{{U_ZealotAiur2,2}}});if(g==2)award(self,{1,{{U_ArtanisVoid,2}}});}break;
 case 66:
  if(k==ROUND_END){n=mass_count(slot,4);for(int i=0;i<n;i++)warp({1,{{U_ZealotPurifier,g}}});mass_complete(slot,n);
   int targets[4],kinds[4],count=0;for(int i=0,cap=min(2,powered(slot)/7)*g;i<cap;i++){unsigned m=warp_target();if(m){targets[count]=__ffs(m)-1;kinds[count++]=U_ColossusPurifier2;}}
   finish_warp(targets,kinds,count,slot);
  }break;
 }
}
}
