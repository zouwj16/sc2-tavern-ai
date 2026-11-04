#pragma once
#include "cards_protoss.cuh"
namespace tavern {
__device__ void Engine::dark(int id,int slot,Event event){
 auto& c=w.board[slot];int k=event.kind,g=golden(c)?2:1;unsigned self=1u<<slot;
 switch(id){
 case 69:if(k==ROUND_END){if(psionic_active(slot))award(self,{1,{{U_HybridDestroyer,g}}});const int races[]={0,2,1},units[]={U_Goliath,U_Dragoon,U_RoachCorpser};for(int i=0;i<3;i++)if(slots(races[i])||slots(4))award(self,{1,{{units[i],g}}});}break;
 case 71:
  if(k==ROUND_END)for(int i=0;i<(g==2?10:6);i++){unsigned mask=0;
   for(int s=1;s<=7;s++)if(live(w.board[s]))for(int j=0;j<w.board[s].unit_count;j++){int u=w.board[s].units[j];if(t.elite[u]&&(t.unit_flags[u]&(1<<2))){mask|=1u<<s;break;}}
   if(mask)random_elite(pick_slot(w,mask),1<<2);
  }break;
 case 73:if(k==ROUND_END)award(self,{1,{{U_HybridDestroyer,(c.flags&PROJECTION)?c.custom[25]*g:0}}});break;
 case 74:
  if(k==ROUND_END)for(int s=1;s<=7;s++)if((adjacent(slot)&(1u<<s))&&(w.board[s].flags&PROJECTION))for(int i=0;i<g;i++)gain_shadow(s);
  if(k==SELF_ENTER||k==ROUND_END){for(int s=1;s<=7;s++)if(adjacent(slot)&(1u<<s))project(s);if(k==ROUND_END&&psionic_active(slot))award(self,{1,{{U_HighTemplarTaldarim,g}}});}break;
 case 75:
  if(k==SELF_ENTER){unsigned mask=slots()&~self;int targets[2],n=0;while(mask&&n<2){int s=pick_slot(w,mask);targets[n++]=s;mask&=~(1u<<s);}take_ordered(slot,targets,n);}break;
 case 77:if(k==ROUND_END&&psionic_active(slot))for(int s=1;s<=7;s++)if(live(w.board[s])&&psionic(w.board[s]))elite(1u<<s,0,-1);break;
 case 79:if(k==SELF_ENTER)for(int s=1;s<=7;s++)if(live(w.board[s])){if(!(w.board[s].flags&PROJECTION))project(s);w.board[s].custom[25]=3;}break;
 case 97:
  if(k==DARK_SELF)award(self,{1,{{U_TaldarimStalker,g}}});
  else if(k==ROUND_END&&__popc(adjacent(slot))==2&&w.board[slot-1].template_id==w.board[slot+1].template_id){
   uint16_t units[200];int n=c.unit_count;for(int i=0;i<n;i++)units[i]=c.units[i];for(int i=0;i<n;i++)grant(i%2?slot-1:slot+1,units[i],1);remove_card(slot);
  }break;
 case 98:if(k==SELF_SELL_PRE)award(adjacent(slot,-1,true,false),{1,{{U_VoidRayTaldarim,min(event.card->custom[21],golden(*event.card)?30:10)}}});break;
 case 99:
  if(k==SELF_ENTER){int stolen=0;for(int s=1;s<=7;s++)if(live(w.board[s])&&dark_container(w.board[s])&&w.board[s].tier<=4){stolen+=w.board[s].custom[21];w.board[s].custom[21]=0;}c.custom[21]+=stolen;award(self,{1,{{U_ColossusTaldarim2,stolen/5}}});w.player[P_SELECTED_CARD]=w.player[P_SELECTED_GOOD]=0;}
  else if(k==ROUND_END){if(c.custom[21]>=8)award(self,{1,{{U_ColossusTaldarim2,g}}});if(c.custom[21]>=16){c.custom[21]-=8;award(self,{1,{{U_ColossusTaldarim2,g}}});}}break;
 case 120:if(k==SELF_ENTER){unsigned mask=adjacent(slot,-1,true,false);if(mask)project(__ffs(mask)-1);}else if(k==ROUND_START){unsigned mask=0;for(int s=1;s<=7;s++)if(live(w.board[s])&&(w.board[s].flags&PROJECTION))mask|=1u<<s;award(mask,{1,{{U_HybridNemesis,g}}});}break;
 }
}
}
