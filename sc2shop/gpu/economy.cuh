#pragma once
#include "hero_actions.cuh"
namespace tavern {
constexpr int CHOICE_FOOTER_ACTION=63;
constexpr int HERO_SKILL_ACTION=64;
__device__ void Engine::sell(int slot){
 auto& original=w.board[slot];if(original.behavior==FACTORY){original.present=0;w.player[P_SELECTED_CARD]=p(w,"gv_玩家正在出售的卡牌")=0;p(w,"gv_是否需要重载挂件")=1;p(w,"gv_反应堆额外生产已更新")=0;return;}
 hero_event(HERO_SOLD,slot,&original);bool hunter=original.template_id==67&&original.behavior==NORMAL;
 w.player[P_SELECTED_CARD]=slot;w.player[P_SELECTED_GOOD]=0;p(w,"gv_玩家正在出售的卡牌")=slot;
 if(!hunter&&original.identity!=3&&original.identity!=9)w.player[P_MINERALS]+=w.player[P_SALE_MINERALS];
 if(!hunter&&original.identity!=9){if(original.template_id>0&&original.template_id<1000)p(w,"gv_本局游戏出售卡牌数量")++;w.operations[2]++;lost_card(slot,original);}
 Card sold=original;original.present=0;for(int i=0,n=golden(sold)?3:1;i<n;i++)return_card(w,t,sold.template_id);
 for(int i=0;i<sold.upgrade_count;i++)if(sold.upgrades[i]==15&&w.player[P_GAS]>=1){unsigned targets=slots(2);if(!targets)continue;int s=pick_slot(w,targets);add_upgrade(s,15);int keep=0;
  for(int j=0;j<sold.unit_count;j++){int u=sold.units[j],f=t.unit_flags[u];if((f&(1<<2))&&!(f&(1<<8)))grant(s,u,1);else sold.units[keep++]=u;}sold.unit_count=keep;gas(w,-1);
 }
 unsigned receivers=adjacent(slot,2);int voids=unit_count(sold,U_VoidPylon);if(receivers&&voids)grant(__ffs(receivers)-1,U_VoidPylon,voids);
 if(sold.identity!=9)for(int i=0;i<sold.unit_count;i++)if(t.unit_flags[sold.units[i]]&(1<<6)){p(w,"gv_当前回合已出售首张具有英雄单位的卡牌")=1;break;}
 emit({SELF_SELL_PRE,slot,&sold},1u<<slot);clear_aux();
 if(!hunter&&sold.identity!=9){emit({SELL_PRE,slot,&sold});if(sold.race==3)for(int s=1;s<=7;s++)if(w.board[s].present)for(int j=0;j<w.board[s].upgrade_count;j++)if(w.board[s].upgrades[j]==38)grant(s,U_PrimalMutalisk,1);emit({SELL_POST,slot,&sold});clear_aux();}
 if(sold.behavior==MINER)minerals(w,2);else if(hunter)hunter_discover(golden(sold));else emit({SELF_SELL_POST,slot,&sold},1u<<slot);
  if(w.hero==56&&!w.hero_state[H_OVERLORD_SALE_SPENT]){for(int i=0;i<sold.unit_count;i++)for(int j=0;j<2&&w.temporary_count<2000;j++)w.temporary_units[w.temporary_count++]=sold.units[i];w.hero_state[H_OVERLORD_SALE_SPENT]=1;p(w,"gv_玩家利用的临时卡牌数量")=max(0,(w.temporary_count-1)/200);}
 if(w.hero==60)w.hero_state[H_ADUN_FRAGMENTS]+=sold.tier;
 w.player[P_SELECTED_CARD]=p(w,"gv_玩家正在出售的卡牌")=0;p(w,"gv_是否需要重载挂件")=1;p(w,"gv_反应堆额外生产已更新")=0;
}
__device__ void Engine::end_rewards(){
 while(w.end_count){PendingReward reward=w.end_rewards[--w.end_count];reward.remaining--;if(w.start_count<40){w.start_rewards[w.start_count++]=reward;p(w,"gv_玩家已经存在的回合开始奖励字符串数量")++;}p(w,"gv_玩家已经存在的回合结束奖励字符串数量")--;}
}
__device__ void Engine::start_rewards(){
 while(w.start_count){PendingReward reward=w.start_rewards[--w.start_count];
  if(reward.kind==2){if(reward.remaining<=0){p(w,"gv_贪得无厌触发次数")++;receive_card(reward.template_id);}else if(w.end_count<40){w.end_rewards[w.end_count++]=reward;p(w,"gv_玩家已经存在的回合结束奖励字符串数量")++;}}
  else{Choice& choice=new_choice();for(int pick=0;pick<4;pick++){
   if(w.conditional_discover_count>=4)w.conditional_discover_count=0;int row=++w.conditional_discover_count,candidates[TEMPLATE_COUNT],n=0;
   for(int pass=0;pass<2&&!n;pass++)for(int id=1;id<TEMPLATE_COUNT;id++)if(field(t,id,PRESENT)&&t.pool_copies[id]>=0){bool seen=false;for(int i=1;i<=row;i++)seen|=w.conditional_discover_templates[i]==id;
    int identity=field(t,id,IDENTITY),tier=field(t,id,TIER);bool included=pass?identity!=2&&identity!=3:tier>=1&&tier<=4&&field(t,id,SUBTYPE)==2&&identity!=0&&identity!=1&&identity!=2&&identity!=3&&field(t,id,PACK)!=8;
    if(included&&!seen)candidates[n++]=id;
   }if(n){int id=candidates[bounded(w,n)];w.conditional_discover_templates[row]=id;choice_option(choice,{1,id,1,0,1,0,0,0});}
  }if(w.choice_count){auto& first=w.choices[w.choice_order[0]];if(first.count||first.footer)w.player[P_SELECTED_CARD]=w.player[P_SELECTED_GOOD]=0;}}
  p(w,"gv_玩家已经存在的回合开始奖励字符串数量")--;
 }
}
__device__ void Engine::apply(int action){
 bool purchase=action>=4&&action<20;int purchased=purchase?w.shop[(action-4)%8+1]:0;bool store_triple=action<12&&purchase&&triple_possible(purchased),discount=w.player[P_PRICE]>0||w.player[P_TRIPLE_PRICE]>0;
 if(action==HERO_SKILL_ACTION){hero_activate();return;}
 if(action>=34&&action<41&&w.hero_state[H_STAGE]){hero_select(action-33);return;}
 if(action==0){
  w.phase=1;hero_event(HERO_ROUND_END);end_rewards();hero_event(HERO_EXTRA_END);emit({ROUND_END,0,nullptr});hero_event(HERO_FOURTH_END);float parts[8];w.round_scores[round_score_slot(w.round)]=score(parts);completed_reward=reward_score(parts);
  w.last_public_score=w.round_scores[round_score_slot(w.round)];if(t.public_values!=t.reward_values){StaticTables public_tables=t;public_tables.reward_values=t.public_values;w.last_public_score=Engine{w,public_tables}.score();}
  if(round_end)*round_end=w;
  if(round_metrics)measure_round(round_metrics+(w.round-1)*56);
  if(w.round==TRAINING_ROUNDS){w.done=1;return;}
  refreshes(w,-w.player[P_TEMP_REFRESH]);for(int s=1;s<=7;s++)if(w.board[s].present)w.board[s].custom[23]=0;
  w.player[P_MINERAL_CAP]=fminf(10,w.player[P_MINERAL_CAP]+1);w.player[P_MINERALS]=w.player[P_MINERAL_CAP];if(w.player[P_GAS]<w.player[P_GAS_CAP])gas(w,max(0,int(w.player[P_GAS_INCOME])));
  w.round++;w.phase=2;hero_event(HERO_PREPARE);if(w.player[P_TAVERN_COST]>=1)w.player[P_TAVERN_COST]--;deal_shop(w,t);w.player[P_FROZEN]=0;p(w,"gv_反应堆额外生产已更新")=1;w.phase=0;
  for(int i=0;i<4;i++){w.previous_operations[i]=w.operations[i];w.operations[i]=0;}
  p(w,"gv_奖励触发器_死亡之握已经记录过首张卡牌")=p(w,"gv_虫后蟑螂变化总数")=0;hero_event(HERO_START_INCOME);start_rewards();w.highest_hatched=0;
  p(w,"gv_当前回合已出售首张具有英雄单位的卡牌")=p(w,"gv_沃菲尔德触发次数")=p(w,"gv_奖励触发器_死亡之握已经记录过首张卡牌")=0;w.temporary_count=0;p(w,"gv_玩家利用的临时卡牌数量")=0;
  hero_event(HERO_ROUND_START);emit({ROUND_START,0,nullptr});hero_event(HERO_FOURTH_START);p(w,"gv_本回合夺取发生次数")=0;
 }else if(action==1){
  w.player[P_FROZEN]=0;if(w.player[P_FREE_REFRESH]>0)refreshes(w,-1,false);else w.player[P_MINERALS]-=w.player[P_REFRESH_COST];
  emit({REFRESH_PRE,0,nullptr});hero_event(HERO_REFRESHED);deal_shop(w,t);emit({REFRESH_POST,0,nullptr});p(w,"gv_玩家尝试刷新酒馆次数")++;w.operations[0]++;
 }else if(action==2){
  int previous=w.player[P_TAVERN_COST];w.player[P_MINERALS]-=previous;w.player[P_TIER]++;p(w,"gv_玩家上次的升级费用")=previous;const int costs[]={5,7,8,9,11};int tier=w.player[P_TIER];if(tier<=5)w.player[P_TAVERN_COST]=costs[tier-1];p(w,"gv_玩家尝试升级酒馆次数")++;emit({TAVERN_UPGRADE,0,nullptr});hero_event(HERO_EXTRA_UPGRADE);hero_event(HERO_UPGRADED);
 }else if(action==3)w.player[P_FROZEN]=!w.player[P_FROZEN];
 else if(action>=12&&action<20){
  int shop=action-11,id=w.shop[shop],target=9;while(w.shop[target])target++;w.player[P_MINERALS]-=purchase_price(id,false,shop);w.player[P_PRICE]=w.player[P_TRIPLE_PRICE]=3;w.player[P_BUY_MODE]=2;
  set_good(w,target,id);clear_good(w,t,shop,false);w.player[P_SELECTED_CARD]=w.player[P_SELECTED_GOOD]=0;
  if(w.player[P_FROZEN]){bool any=false;for(int s=1;s<=8;s++)any|=w.shop[s];w.player[P_FROZEN]=any;}
 }else if(action>=47&&action<53){
  int shop=action-38,id=w.shop[shop],identity=field(t,id,IDENTITY);if(identity!=3&&identity!=9)w.player[P_MINERALS]+=w.player[P_RESERVE_SALE_MINERALS];if(id==67)hunter_discover();if(w.hero==60)w.hero_state[H_ADUN_FRAGMENTS]+=field(t,id,TIER);clear_good(w,t,shop,true);w.player[P_SELECTED_CARD]=w.player[P_SELECTED_GOOD]=0;
 }else if((action>=4&&action<12)||(action>=41&&action<47)){
  bool buy=action<12;int shop=buy?action-3:action-32,id=w.shop[shop];bool tr=triple_possible(id);w.player[P_SELECTED_CARD]=0;w.player[P_SELECTED_GOOD]=shop;
  if(buy){w.player[P_MINERALS]-=purchase_price(id,tr,shop);w.player[P_BUY_MODE]=tr?3:1;w.player[P_PRICE]=w.player[P_TRIPLE_PRICE]=3;}
  if(tr){if(buy)clear_good(w,t,shop,false);triple(id);if(!buy)clear_good(w,t,shop,false);}
  else if(begin_deployment(id,shop)){if(buy)clear_good(w,t,shop,false);}
  else{int slot=1;while(w.board[slot].present)slot++;clear_good(w,t,shop,false);enter_card(id,slot);}
  if(!w.selection.active)w.player[P_SELECTED_GOOD]=0;
  if(buy&&w.player[P_FROZEN]){bool any=false;for(int s=1;s<=8;s++)any|=w.shop[s];w.player[P_FROZEN]=any;}
 }else if(action>=20&&action<27)sell(action-19);
 else if(action>=27&&action<34){
  int slot=action-26;w.player[P_SELECTED_CARD]=slot;w.player[P_SELECTED_GOOD]=0;gas(w,-w.player[P_UPGRADE_GAS]);p(w,"gv_要添加效果的目标卡牌索引")=slot;
  Choice& choice=new_choice(C_NONE,w.board[slot].instance_id,F_DECLINE_UPGRADE);hero_upgrade_options(choice,slot);w.player[P_SELECTED_CARD]=0;
 }else if(action>=53&&action<63)choose_card(action-52);
 else if(action==CHOICE_FOOTER_ACTION){
  if(w.target.kind){finish_target();return;}Choice& choice=w.choices[w.choice_order[0]];
  if(choice.footer==F_EVOLUTION_REFRESH){if(w.hero_state[H_EVOLUTION_FREE])w.hero_state[H_EVOLUTION_FREE]--;else minerals(w,-1);w.hero_state[H_EVOLUTION_REFRESHES]++;evolution_menu(choice.id);return;}
  if(choice.footer==F_HERO_CANCEL){if(choice.purpose==C_HERO_ORACLE)w.hero_state[H_USED]=0;close_choice(choice.id);return;}
  if(choice.footer==F_MEDIVAC_DECLINE){minerals(w,2);close_choice(choice.id);return;}
  gas(w,1);if(w.hero==46&&w.hero_state[H_PROGRESS]){gas(w,1);w.hero_state[H_PROGRESS]=0;}
  w.player[P_SELECTED_CARD]=0;for(int s=1;s<=7;s++)if(w.board[s].present&&w.board[s].instance_id==choice.linked){w.player[P_SELECTED_CARD]=s;break;}w.player[P_SELECTED_GOOD]=0;close_choice(choice.id);
 }else if(action>=34&&action<41){
  int slot=action-33;if(w.selection.active){Selection selection=w.selection;p(w,"gv_chosen_position")=slot;w.selection.active=0;deploy(selection,slot);p(w,"gv_选择场上位置中")=0;if(w.hero==45)core_purchase(selection.deploy_template,selection.shop_slot);}else finish_target(slot);
 }
 if(purchase)hero_bought(store_triple,purchased,discount,(action-4)%8+1);
}
__device__ void Engine::legal(bool* output)const{
 for(int i=0;i<65;i++)output[i]=false;if(w.done)return;
 if(w.hero_state[H_STAGE]){unsigned mask=hero_targets();for(int s=1;s<=7;s++)output[s+33]=mask&(1u<<s);return;}
 if(w.selection.active){
  bool kerrigan=w.selection.deploy_template==76,unmerged=false;for(int s=1;s<=7;s++)unmerged|=w.board[s].present&&w.board[s].template_id==76&&w.board[s].subtype!=1;
  for(int s=1;s<=7;s++)output[s+33]=w.selection.buttons[s]>0;
  if(kerrigan&&unmerged){if(__popc(slots())==7){bool first=true;for(int s=1;s<=7;s++)if(output[s+33]){output[s+33]=first;first=false;}}
   else for(int slot=1;slot<=7;slot++)if(output[slot+33]){int board[8];for(int s=1;s<=7;s++)board[s]=w.board[s].present?(w.board[s].template_id==76&&w.board[s].subtype!=1?2:1):0;int empty=slot;while(empty<=7&&board[empty])empty++;int d=1;if(empty==8){empty=slot;d=-1;while(board[empty])empty--;}for(int i=empty;i!=slot;i-=d){board[i]=board[i-d];board[i-d]=0;}output[slot+33]=(slot>1&&board[slot-1]==2)||(slot<7&&board[slot+1]==2);}
  }return;
 }
 if(w.target.kind){for(int s=1;s<=7;s++)output[s+33]=(w.target.slots&(1u<<s))&&w.board[s].present&&s!=w.target.origin;output[CHOICE_FOOTER_ACTION]=w.target.kind!=T_HATCHERY_SALE;return;}
 if(w.choice_count){const auto& c=w.choices[w.choice_order[0]];bool any=false;int first=-1;
  for(int i=0;i<c.count;i++){bool allow=c.options[i].accepts_mouse;if(allow&&first<0)first=i;
   if(c.purpose==C_HERO_EVOLUTION&&allow){allow=false;for(int s=1;s<=7;s++)if(w.board[s].present)for(int j=0;j<w.board[s].unit_count;j++)allow|=bool(evolution_target(w.board[s].units[j],c.options[i]));}
   if(c.purpose==C_HERO_STARPORT)allow&=c.options[i].value!=w.hero_state[H_STARPORT_MODE];output[53+i]=allow;any|=allow;
  }if(c.purpose==C_HERO_EVOLUTION&&!any&&first>=0)output[53+first]=true;
  output[CHOICE_FOOTER_ACTION]=c.footer&&(c.footer!=F_EVOLUTION_REFRESH||w.hero_state[H_EVOLUTION_FREE]||w.player[P_MINERALS]>=1);return;
 }
 output[0]=output[3]=true;output[HERO_SKILL_ACTION]=hero_available();
 output[1]=!w.player[P_BLOCK_REFRESH]&&(w.player[P_FREE_REFRESH]>0||w.player[P_MINERALS]>=w.player[P_REFRESH_COST]);
 output[2]=w.player[P_CAN_UPGRADE]&&w.player[P_TIER]<6&&w.player[P_MINERALS]>=w.player[P_TAVERN_COST];
 int board=__popc(slots()),reserve=0;for(int s=9;s<15;s++)reserve+=bool(w.shop[s]);
 for(int s=1;s<=8;s++)if(w.shop[s]){int id=w.shop[s],identity=field(t,id,IDENTITY);bool tr=triple_possible(id);
  output[s+3]=identity!=10&&(board<7||(identity==3&&board)||tr)&&(tr||!w.player[P_BLOCK_BUY])&&w.player[P_MINERALS]>=purchase_price(id,tr,s)&&!(identity==3&&!board);
  output[s+11]=reserve<6&&!w.player[P_BLOCK_BUY]&&w.player[P_MINERALS]>=purchase_price(id,false,s);
 }
 for(int s=1;s<=7;s++)if(w.board[s].present){output[s+19]=!(w.board[s].flags&SALE_PROTECTED)&&w.board[s].behavior!=FACTORY;output[s+26]=w.player[P_GAS]>=w.player[P_UPGRADE_GAS]&&w.board[s].upgrade_count<w.player[P_UPGRADE_CAP];}
 for(int s=1;s<=6;s++)if(w.shop[s+8]){int id=w.shop[s+8],identity=field(t,id,IDENTITY);output[s+46]=true;output[s+40]=identity!=10&&(board<7||triple_possible(id)||(identity==3&&board))&&!(identity==3&&!board);}
}
}
