#pragma once
#include "cards_special.cuh"
namespace tavern {
__device__ void Engine::champions(int id,int slot,Event event){
 auto& c=w.board[slot];int k=event.kind,g=golden(c)?2:1;unsigned self=1u<<slot;
 switch(id){
 case 76:
  if(k==SELF_ENTER){
   for(int s=1;s<=7;s++)if((adjacent(slot)&(1u<<s))&&w.board[s].template_id==76&&w.board[s].subtype!=1){
    auto& receiver=w.board[s];for(int j=0;j<receiver.unit_count;j++)if(receiver.units[j]==U_KerriganGhostLab)receiver.units[j]=U_KerriganChar;
    receiver.instance_id=c.instance_id;remove_card(slot);receiver.tier=12;receiver.subtype=1;receiver.behavior=QUEEN;return;
   }
   unsigned left=adjacent(slot,-1,true,false);if(left){int s=__ffs(left)-1;auto& receiver=w.board[s];if(receiver.subtype!=1){float life=pos(w,"gv_献祭生命值",s);uint16_t units[200];int n=receiver.unit_count;for(int j=0;j<n;j++)units[j]=receiver.units[j];for(int j=0;j<n;j++)grant(slot,units[j],1);remove_card(s);pos(w,"gv_献祭生命值",slot)+=life;}}
   add_upgrade(slot,1);
  }break;
 case 78:
  if(k==SELF_ENTER){int candidates[TEMPLATE_COUNT],n=0;for(int i=1;i<TEMPLATE_COUNT;i++)if(field(t,i,PRESENT)&&field(t,i,IDENTITY)==0&&i!=93&&t.pool_copies[i]>=0)candidates[n++]=i;
   if(n){int id=candidates[bounded(w,n)];p(w,"gv_与有荣焉抽出卡牌")=id;receive_card(id);}remove_card(slot);
  }break;
 case 80:if(k==SELF_ENTER){add_upgrade(slot,randint(w,2,40));for(int s=1;s<=7;s++)if(adjacent(slot)&(1u<<s))add_upgrade(s,randint(w,2,40));}break;
 case 81:
  if(k==SELF_ENTER){add_upgrade(slot,16);unsigned left=adjacent(slot,-1,true,false);if(left){auto& receiver=w.board[__ffs(left)-1];if(receiver.tier>=1&&receiver.tier<=6)receive_card(receiver.template_id);}left=adjacent(slot,-1,true,false);if(left)take_cards(__ffs(left)-1,self);}break;
 case 82:
  if(k==SELF_ENTER){float highest[3]={0,0,0};for(int s=1;s<=7;s++)if(live(w.board[s])){float v=card_value(s);for(int i=0;i<3;i++)if(v>highest[i]){float old=highest[i];highest[i]=v;v=old;}}
   const int kinds[]={U_HammerSecurity,U_MengskVikingFighter,U_MengskSiegeTank,U_MengskThor2,U_MengskBC2,U_GhostRG};
   while(card_value(slot)<=highest[2]){float probability=curand_uniform(&w.rng)*100;int which=0;for(int i=0;i<6;i++){float bound=i?16.6f:17.f;if(probability<=bound){which=i;break;}probability-=bound;}award(self,{1,{{kinds[which],1}}});}
  }break;
 case 83:
  if(k==ROUND_START){uint16_t units[200];int n=0;for(int i=0;i<c.unit_count;i++)if(!(t.unit_flags[c.units[i]]&(1<<8)))units[n++]=c.units[i];remove_card(slot);unsigned eggs=n?ensure_egg():0;
   for(int i=0;i<n;i++)for(int s=1;s<=7;s++)if(eggs&(1u<<s))grant(s,units[i],1);emit({SPAWN_SELF,slot,nullptr},self);emit({SPAWN_ANY,slot,nullptr});
  }break;
 case 84:
  if(k==ROUND_END){for(int s=1;s<=7;s++)if(live(w.board[s])){int best=0;float value=-INFINITY;auto& other=w.board[s];for(int i=0;i<other.unit_count;i++){int u=other.units[i];if(!(t.unit_flags[u]&((1<<6)|(1<<8)))&&economic(t,u)>value){best=u;value=economic(t,u);}}if(best&&value>0)grant(slot,best,g);}
   if(card_value(slot)>=6000){int best=0;float value=0;for(int s=1;s<=7;s++)if(s!=slot&&live(w.board[s])&&card_value(s)>value){best=s;value=card_value(s);}if(best)take_cards(best,self);}
  }break;
 case 85:
  if(k==SELF_SELL_PRE){unsigned left=adjacent(slot,-1,true,false);if(left){int s=__ffs(left)-1;auto& receiver=w.board[s];if(!receiver.dark_container&&(receiver.template_id<95||receiver.template_id>100))receiver.dark_container=1;
   uint16_t units[200];int n=0;for(int j=0;j<event.card->unit_count;j++)if(!(t.unit_flags[event.card->units[j]]&(1<<8)))units[n++]=event.card->units[j];
   for(int j=0;j<n;j++){int keep=0;bool removed=false;for(int i=0;i<event.card->unit_count;i++){int u=event.card->units[i];if(!removed&&u==units[j])removed=true;else event.card->units[keep++]=u;}event.card->unit_count=keep;award(left,{1,{{units[j],1}}});}
  }}break;
 case 92:if(k==SELL_PRE){int best=0;float value=-INFINITY;for(int i=0;i<event.card->unit_count;i++){int u=event.card->units[i];if(!(t.unit_flags[u]&(1<<8))&&economic(t,u)>value){best=u;value=economic(t,u);}}if(best)award(self,{1,{{best,1}}});}break;
 case 94:if(k==ROUND_END)award(self,{1,{{U_NowadaysMarine,10}}});else if(k==ROUND_START)mission(slot,14,4);else if(k==MISSION_SELF&&c.custom[14]==4){int best=0;float value=-INFINITY;for(int s=1;s<=7;s++)if(live(w.board[s])&&card_value(s)>value){best=s;value=card_value(s);}if(best)take_cards(best,self);}break;
 case 114:{int n=0;if(k==ROUND_END){for(int s=1;s<=7;s++)n+=live(w.board[s])&&bool(w.board[s].flags&PROJECTION);if(g==1)n/=2;}else if(k==GAIN_SHADOW_ANY)n=g;for(int i=0;i<n;i++)award(self,{1,{{RANDOM_UNITS[bounded(w,RANDOM_UNIT_COUNT)],1}}});break;}
 case 116:if(k==ROUND_END)hatch(slot,{1,{{U_NovaInfestedBanshee,g}}});else if(k==SELL_PRE&&aura(116)==slot){float value=pos(w,"gv_献祭卡牌额外资源",event.subject);for(int i=0;i<event.card->unit_count;i++)value+=economic(t,event.card->units[i]);if((event.card->race==1||event.card->race==4)&&value>=3600)award(self,{1,{{U_StukovApocalisk,1}}});}break;
 case 171:
  if(k==ROUND_END&&aura(171)==slot){w.testing_count=c.unit_count;for(int i=0;i<c.unit_count;i++)w.testing_units[i]=c.units[i];p(w,"gv_临时单位数量")=w.testing_count;c.unit_count=0;}
  else if(k==ROUND_START&&aura(171)==slot)for(int i=0;i<w.testing_count;i++)award(self,{1,{{w.testing_units[i],1}}});break;
 }
}
}
