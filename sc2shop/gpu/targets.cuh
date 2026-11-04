#pragma once
#include "mechanics.cuh"
#include "choices.cuh"
namespace tavern {
__device__ bool Engine::target_eligible(const Target& request,int slot)const{
 const auto& c=w.board[slot];
 switch(request.kind){
 case T_HATCHERY_SALE:for(int i=0;i<c.unit_count;i++)if(!(t.unit_flags[c.units[i]]&((1<<5)|(1<<6)|(1<<8))))return true;return false;
 case T_REMOVE_UPGRADE:return c.upgrade_count;
 case T_SPREAD_SHADOW:return c.flags&PROJECTION;
 case T_NARUD:return c.template_id>0&&c.tier>=1&&c.tier<=5&&!w.narud_destroyed[c.template_id];
 case T_MOBILIZE_MINER:return c.tier<=5;
 case T_MOBILIZE_TRANSFER:return c.template_id!=-1;
 case T_NAGITO_FIRST:case T_NAGITO_SECOND:
  if((c.flags&GOLD)||c.identity==8)return false;
  return request.kind!=T_NAGITO_SECOND||(slot!=w.nagito_first&&(!w.nagito_first||c.race!=w.board[w.nagito_first].race));
 default:return true;
 }
}
__device__ bool Engine::start_target(Target request){
 request.slots=0;for(int s=1;s<=7;s++)if(w.board[s].present&&s!=request.origin&&target_eligible(request,s))request.slots|=1u<<s;
 if(!request.slots)return false;
 if(w.target.kind){
  if(w.target_count<50){w.target_queue[w.target_count++]=request;p(w,"gv_应用效果触发器数量")=w.target_count;}
  p(w,"gv_效果排除数量")=0;return false;
 }
 w.target=request;p(w,"gv_效果发起卡")=request.origin;p(w,"gv_效果排除数量")=0;p(w,"gv_应用效果中")=1;return true;
}
__device__ void Engine::combine(int source,int target){
 auto& c=w.board[target];auto& consumed=w.board[source];
 c.instance_id=++w.next_board_id;w.player[P_LAST_ENTERED]=target;pos(w,"gv_StopAnyPylonEffect",target)=1;
 if((c.flags&GOLD)||(consumed.flags&GOLD)||c.race==consumed.race){clear_aux();return;}
 c.flags|=UNITS2|GOLD|(consumed.flags&(EVOLVED3|SALE_PROTECTED|PROJECTION));c.tier=max(c.tier,consumed.tier);
 for(int i=0;i<consumed.role_count;i++)c.roles[c.role_count++]=consumed.roles[i];
 c.war_pig_warps+=consumed.war_pig_warps;c.dark_container|=consumed.dark_container;c.identity=8;c.subtype=0;
 for(int i=0;i<21;i++)c.custom[i]=0;c.custom[24]=c.custom[25]=0;
 for(int i=21;i<=23;i++)c.custom[i]+=consumed.custom[i];
 pos(w,"gv_献祭卡牌额外资源",target)+=pos(w,"gv_献祭卡牌额外资源",source);
 pos(w,"gv_献祭生命值",target)+=pos(w,"gv_献祭生命值",source);
 uint16_t units[200];int n=consumed.unit_count;for(int i=0;i<n;i++)units[i]=consumed.units[i];for(int i=0;i<n;i++)grant(target,units[i],1);
 for(int i=0;i<consumed.upgrade_count;i++){int u=consumed.upgrades[i];if(c.upgrade_count<w.player[P_UPGRADE_CAP]&&upgrade_eligible(c,u))c.upgrades[c.upgrade_count++]=u;}
 if(consumed.race!=3&&c.race!=3)c.race=3;else if(c.race==3)c.race=consumed.race;
 remove_card(source);if(has_upgrade(c,1))sacrifice(target);c.flags&=~UNITS2;clear_aux();
}
__device__ void Engine::finish_target(int slot){
 Target request=w.target;
 if(slot){
  p(w,"gv_效果应用卡")=slot;auto& c=w.board[slot];
  switch(request.kind){
  case T_HATCHERY_SALE:{Batch batch={};for(int j=0;j<(request.gold?2:1);j++){int best=0;float value=-INFINITY;for(int i=0;i<c.unit_count;i++){int u=c.units[i];if(!(t.unit_flags[u]&((1<<5)|(1<<6)|(1<<8)))&&economic(t,u)>value){best=u;value=economic(t,u);}}if(best){remove_unit(slot,best);batch.units[batch.count++]={best,1};}}if(batch.count)hatch(slot,batch);break;}
  case T_CHANGE_RACE:{int choices[4],n=0;for(int race=0;race<4;race++)if(race!=c.race)choices[n++]=race;c.race=choices[bounded(w,n)];break;}
  case T_ADD_PYLONS:{auto& origin=w.board[request.origin].present?w.board[request.origin]:w.retired[request.origin];award(1u<<slot,{1,{{U_Pylon,golden(origin)?4:2}}});break;}
  case T_REMOVE_UPGRADE:{
   Choice& choice=new_choice(request.gold?C_REMOVE_UPGRADE_GOLD:C_REMOVE_UPGRADE,slot);
   int affected=p(w,"gv_要添加效果的目标卡牌索引");affected=affected&&w.board[affected].present?w.board[affected].instance_id:0;
   for(int i=0;i<c.upgrade_count;i++)choice_option(choice,{3,c.upgrades[i],affected,0,1,0,0,0});
   if(choice.id){for(int i=w.choice_count-1;i>0;i--)w.choice_order[i]=w.choice_order[i-1];w.choice_order[0]=choice.id;}break;
  }
  case T_SWAP_ON_SALE:{
   int origin=request.origin;Card temp=w.board[origin];w.board[origin]=w.board[slot];w.board[slot]=temp;
   for(int s:{origin,slot})if(w.board[s].present){w.board[s].location=s;w.board[s].flags&=~UNITS2;}
   float v=pos(w,"gv_献祭卡牌额外资源",origin);pos(w,"gv_献祭卡牌额外资源",origin)=pos(w,"gv_献祭卡牌额外资源",slot);pos(w,"gv_献祭卡牌额外资源",slot)=v;
   v=pos(w,"gv_献祭生命值",origin);pos(w,"gv_献祭生命值",origin)=pos(w,"gv_献祭生命值",slot);pos(w,"gv_献祭生命值",slot)=v;break;
  }
  case T_SPREAD_SHADOW:c.flags&=~PROJECTION;for(int s=1;s<=7;s++)if(adjacent(slot)&(1u<<s))project(s);break;
  case T_SHADOW_FUSION:if(c.flags&PROJECTION)gain_shadow(slot);else project(slot);take_cards(slot,1u<<request.origin);break;
  case T_NARUD:{
   int id=c.template_id,race=c.race,tier=c.tier;remove_card(slot);int candidates[TEMPLATE_COUNT],count=0;
   for(int v=1;v<TEMPLATE_COUNT;v++)if(field(t,v,PRESENT)&&field(t,v,TIER)==tier&&field(t,v,RACE)==race&&v!=id&&w.remaining[v]>=1&&field(t,v,IDENTITY)!=2&&field(t,v,PACK)!=2&&field(t,v,PACK)!=3){int pick=bounded(w,count+1);candidates[count]=v;int previous=candidates[pick];candidates[pick]=v;candidates[count]=previous;count++;}
   if(count){Choice& choice=new_choice();for(int i=0;i<min(3,count);i++){int v=candidates[i];w.remaining[v]--;choice_option(choice,{1,v,1,0,1,0,0,0});}
    if(choice.id){for(int i=w.choice_count-1;i>0;i--)w.choice_order[i]=w.choice_order[i-1];w.choice_order[0]=choice.id;}
   }w.narud_destroyed[id]=1;break;
  }
  case T_MOBILIZE_MINER:add_upgrade(slot,25);if(!request.gold)gas(w,-2);break;
  case T_MOBILIZE_TRANSFER:for(int i=0;i<w.mobilized_count;i++)grant(slot,w.mobilized_units[i],1);break;
  case T_NAGITO_FIRST:w.nagito_first=slot;p(w,"gv_狛枝凪斗效果第1次应用卡索引")=slot;start_target({request.origin,T_NAGITO_SECOND,0,0});break;
  case T_NAGITO_SECOND:take_cards(w.nagito_first,1u<<request.origin);combine(slot,w.nagito_first);break;
  }
 }
 w.target={};p(w,"gv_效果应用卡")=p(w,"gv_效果发起卡")=p(w,"gv_效果排除数量")=p(w,"gv_应用效果中")=0;
 w.player[P_SELECTED_CARD]=w.player[P_SELECTED_GOOD]=0;
 while(w.target_count&&!w.target.kind){Target next=w.target_queue[0];w.target_count--;for(int i=0;i<w.target_count;i++)w.target_queue[i]=w.target_queue[i+1];p(w,"gv_应用效果触发器数量")=w.target_count;start_target(next);}
}
}
