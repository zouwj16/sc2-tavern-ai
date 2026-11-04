#pragma once
#include "events.cuh"
namespace tavern {
__device__ void Engine::enter_card(int id,int slot){
 make_card(w.board[slot],t,id,slot);w.board[slot].instance_id=++w.next_board_id;w.player[P_LAST_ENTERED]=slot;
 pos(w,"gv_空降计数器",slot)=pos(w,"gv_献祭卡牌额外资源",slot)=pos(w,"gv_献祭生命值",slot)=0;
 emit({ENTER_PRE,slot,nullptr});hero_event(HERO_ENTERED,slot);emit({ENTER_POST,slot,nullptr});
 p(w,"gv_是否需要重载挂件")=1;p(w,"gv_反应堆额外生产已更新")=0;remove_unit(slot,U_BlightbringerEgg,-1);
 emit({SELF_ENTER,slot,nullptr},1u<<slot);w.operations[1]++;
}
__device__ bool Engine::triple_possible(int id)const{
 int count=0;for(int s=1;s<=7;s++){auto& c=w.board[s];count+=c.present&&c.template_id==id&&!(c.flags&GOLD)&&c.identity!=6&&c.identity!=8;}return count>=(w.hero==58?1:2);
}
__device__ void Engine::receive_card(int id){
 if(id<=0)return;w.player[P_SELECTED_CARD]=0;
 for(int s=9;s<15;s++)if(!w.shop[s]){set_good(w,s,id);return;}
 if(__popc(slots())==7){return_card(w,t,id);return;}
 if(triple_possible(id))triple(id);
 else if(targeted(id)||field(t,id,IDENTITY)==3||w.hero==7){p(w,"gv_定点部署id核实")=0;begin_deployment(id);}
 else for(int s=1;s<=7;s++)if(!w.board[s].present){enter_card(id,s);break;}
}
__device__ bool Engine::begin_deployment(int id,int shop_slot){
 if(field(t,id,IDENTITY)!=3&&!targeted(id)&&w.hero!=7)return false;
 p(w,"gv_当前定点部署的商店位置索引")=shop_slot;if(shop_slot!=-1)p(w,"gv_定点部署id核实")=w.shop_ids[shop_slot];
 if(field(t,id,IDENTITY)==3&&!slots()){p(w,"gv_当前定点部署的商店位置索引")=-1;return true;}
 p(w,"gv_部署卡牌模板索引")=id;p(w,"gv_定点部署中")=1;p(w,"gv_上一次定点部署的商品的id")=p(w,"gv_定点部署id核实");
 w.selection.active=1;w.selection.deploy_template=id;w.selection.shop_slot=shop_slot;w.selection.buttons[0]=0;
 bool contiguous=true;for(int s=7;s>=1;s--){contiguous&=w.board[s].present;w.selection.buttons[s]=field(t,id,IDENTITY)==3?int(w.board[s].present):contiguous?2:1;}
 p(w,"gv_选择场上位置中")=1;return true;
}
__device__ void Engine::deploy(Selection selection,int slot){
 int expected=p(w,"gv_定点部署id核实");if(selection.shop_slot!=-1&&(expected==-1||w.shop_ids[selection.shop_slot]==expected))clear_good(w,t,selection.shop_slot,false);
 int id=selection.deploy_template;
 if(field(t,id,IDENTITY)==3)auxiliary(id,slot);
 else if(__popc(slots())<7){
  int empty=slot;while(empty<=7&&w.board[empty].present)empty++;
  int direction=1;if(empty==8){direction=-1;empty=slot;while(w.board[empty].present)empty--;}
  for(int target=empty;target!=slot;target-=direction){int source=target-direction;w.board[target]=w.board[source];w.board[source].present=0;w.board[target].location=target;w.board[target].flags&=~UNITS2;
   if(w.target.kind){if(w.target.origin==source){w.target.origin=target;p(w,"gv_效果发起卡")=target;}if(w.target.slots&(1u<<source))w.target.slots=(w.target.slots&~(1u<<source))|(1u<<target);}
   for(int i=0;i<w.target_count;i++)if(w.target_queue[i].origin==source)w.target_queue[i].origin=target;
   pos(w,"gv_献祭卡牌额外资源",target)=pos(w,"gv_献祭卡牌额外资源",source);pos(w,"gv_献祭生命值",target)=pos(w,"gv_献祭生命值",source);
  }enter_card(id,slot);
 }
 if(selection.shop_slot>=1&&selection.shop_slot<=8)w.player[P_SELECTED_GOOD]=0;
 p(w,"gv_定点部署中")=0;p(w,"gv_当前定点部署的商店位置索引")=-1;p(w,"gv_辅助卡强制进场")=0;
}
__device__ void Engine::auxiliary(int id,int slot){
 auto& c=w.board[slot];unsigned self=1u<<slot;
 switch(id){
 case 154:{int count=0;for(int i=0,n=c.unit_count;i<n&&count<5;i++){int u=c.units[i],flags=t.unit_flags[u];if((flags&(1<<2))&&!(flags&(1<<8))&&u!=U_InfestedTerranCampaign){count++;change_units(slot,u,U_InfestedTerranCampaign);}}remove_unit(slot,U_InfestedTerranCampaign,count);if(count)spawn({1,{{U_InfestedTerranCampaign,count}}},slot);break;}
 case 155:if(c.race!=2)c.war_pig_warps++;break;
 case 156:add_upgrade(slot,2);break;
 case 157:minerals(w,1);emit({SELF_ENTER,slot,nullptr},self);remove_card(slot);break;
 case 158:if(w.player[P_TIER]>=5)change_addon(slot,U_TechReactor);break;
 case 159:{award(self,{1,{{U_Spectre,1}}});int index=0,threshold=0;switch(c.template_id){case 1:index=7;threshold=2;break;case 3:index=8;threshold=5;break;case 9:index=9;threshold=2;break;case 10:index=10;threshold=3;break;case 21:index=12;threshold=6;break;case 94:index=14;threshold=4;break;}
  if(c.behavior==OUTLAW){const int thresholds[]={4,2,4,6,4,6,4};int stage=min(c.custom[24],7);threshold=0;if(stage>=1){index=stage-1;threshold=thresholds[index];}}
  if(threshold&&c.custom[index]<threshold){c.custom[index]=threshold;int repeat=index==12&&golden(c)?2:1;for(int i=0;i<repeat;i++){emit({MISSION_SELF,slot,nullptr},self);emit({MISSION_ANY,slot,nullptr});}for(int i=0;i<repeat;i++)emit({MISSION_AFTER,slot,nullptr},self);}break;}
 case 160:award(self,{3,{{U_SCV,1},{U_Probe,1},{U_Drone,1}}});minerals(w,1);break;
 }clear_aux();
}
__device__ void Engine::triple(int id){
 int first=0,second=0;for(int s=1;s<=7;s++)if(w.board[s].present&&w.board[s].template_id==id&&!(w.board[s].flags&GOLD)){if(!first)first=s;else{second=s;break;}}
 Card empty={};auto& c=w.board[first];auto& consumed=second?w.board[second]:empty;p(w,"gv_玩家三连次数")++;w.operations[3]++;p(w,"gv_要添加效果的目标卡牌索引")=first;
 c.flags|=GOLD|UNITS2|(consumed.flags&(SALE_PROTECTED|EVOLVED3|PROJECTION));
 for(int i=0;i<consumed.unit_count&&c.unit_count<200;i++)if(consumed.units[i]!=U_Beacon_TerranSmall)c.units[c.unit_count++]=consumed.units[i];
 c.tier=max(c.tier,consumed.tier);for(int i=0;i<21;i++)c.custom[i]=0;for(int i=21;i<=23;i++)c.custom[i]+=consumed.custom[i];c.custom[25]=max(c.custom[25],consumed.custom[25]);
 c.role_count=1;c.roles[0]={id,0,{}};c.war_pig_warps=c.dark_container=0;
 pos(w,"gv_献祭卡牌额外资源",first)+=pos(w,"gv_献祭卡牌额外资源",second);pos(w,"gv_献祭卡牌额外资源",second)=0;
 pos(w,"gv_献祭生命值",first)+=pos(w,"gv_献祭生命值",second);pos(w,"gv_献祭生命值",second)=0;
 for(int i=0;i<consumed.upgrade_count&&c.upgrade_count<w.player[P_UPGRADE_CAP];i++)if(upgrade_eligible(c,consumed.upgrades[i]))c.upgrades[c.upgrade_count++]=consumed.upgrades[i];
 if(second){consumed.present=0;lost_card(second,consumed);pos(w,"gv_空降计数器",second)=0;}c.flags&=~UNITS2;fix_addons(first);if(has_upgrade(c,1))sacrifice(first);
 Choice& choice=new_choice();int tier=min(6,int(w.player[P_TIER])+1);if(w.hero==19)prepare_discover(c.race,tier,tier);
 for(int i=0;i<3;i++){int value;if(w.hero==19)value=take_discover(i+1);else{if(w.triple_draw_index==3){w.triple_draw_index=0;prepare_discover(-1,tier,tier);}value=take_discover(++w.triple_draw_index);}if(value)choice_option(choice,{1,value,1,0,1,0,0,0});}
 if(c.upgrade_count<w.player[P_UPGRADE_CAP]){int candidates[6],n=0;for(int u=4;u<=9;u++){bool present=false;for(int j=0;j<c.upgrade_count;j++)present|=t.upgrade_definitions[c.upgrades[j]*2]==t.upgrade_definitions[u*2];if(!present)candidates[n++]=u;}if(!n)for(int u=4;u<=9;u++)if(!t.upgrade_definitions[u*2+1])candidates[n++]=u;choice_option(choice,{4,candidates[bounded(w,n)],c.instance_id,0,1,0,0,0});}
 p(w,"gv_是否需要重载挂件")=1;p(w,"gv_反应堆额外生产已更新")=0;emit({SELF_ENTER,first,nullptr},1u<<first);emit({TRIPLE_ANY,first,nullptr});hero_event(HERO_TRIPLED);
}
__device__ void Engine::hunter_discover(bool gold){
 for(int i=0;i<(gold?2:1);i++){Choice& choice=new_choice();prepare_discover(-1,1,1,0,0,67);int discarded=take_discover(1);for(int j=2;j<=3;j++){int id=take_discover(j);if(id)choice_option(choice,{1,id,1,0,1,0,0,0});}return_card(w,t,discarded);}
 w.player[P_SELECTED_CARD]=w.player[P_SELECTED_GOOD]=0;
}
__device__ void Engine::choose_card(int index){
 Choice& choice=w.choices[w.choice_order[0]];Option option=choice.options[index-1];choice.selected=index;
 if(option.kind==4){for(int s=1;s<=7;s++)if(w.board[s].present&&w.board[s].instance_id==option.affected){add_upgrade(s,option.value);if(option.boolean){w.player[P_SELECTED_CARD]=s;w.player[P_SELECTED_GOOD]=0;}break;}}
 else if(option.kind==1)receive_card(option.value);
 if(choice.purpose>=C_HERO_DISCOVER)hero_choose(choice,option);
 switch(choice.purpose){
 case C_REMOVE_UPGRADE:case C_REMOVE_UPGRADE_GOLD:{auto& c=w.board[choice.linked];if(c.present)for(int i=0;i<c.upgrade_count;i++)if(c.upgrades[i]==option.value){for(int j=i+1;j<c.upgrade_count;j++)c.upgrades[j-1]=c.upgrades[j];c.upgrade_count--;break;}gas(w,choice.purpose==C_REMOVE_UPGRADE_GOLD?2:1);break;}
 case C_GREEDY:w.greedy_serial++;if(w.end_count<40){w.end_rewards[w.end_count++]={2,option.value,2,w.greedy_serial,0};p(w,"gv_玩家已经存在的回合结束奖励字符串数量")++;}break;
 case C_CARD_VARIANT:complete_variant(choice,option);break;
 case C_SCORCHED_EARTH:if(option.value){if(option.mode==O_ONE){unsigned mask=adjacent(choice.linked);for(int s=1;s<=7;s++)if(mask&(1u<<s)){remove_card(s);minerals(w,3);}}for(int s=8;s<15;s++)if(w.shop[s]&&field(t,w.shop[s],IDENTITY)!=3){clear_good(w,t,s,true);w.player[P_SELECTED_GOOD]=0;minerals(w,3);}}break;
 }close_choice(choice.id);hero_event(HERO_AFTER_CHOICE);
}
}
