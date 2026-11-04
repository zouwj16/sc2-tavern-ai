#pragma once
#include "hero_sixth.cuh"
namespace tavern {
__device__ void Engine::starport(bool start){
 const int types[]={U_Wraith,U_VikingFighter,U_Banshee,0};int target=types[w.hero_state[H_STARPORT_MODE]];
 for(int s=1;s<=7;s++)if(live(w.board[s])){auto& c=w.board[s];
  if(start){if(!target)continue;uint16_t candidates[200];int n=0;
   for(int i=0;i<c.unit_count;i++){int u=c.units[i],f=t.unit_flags[u];if((f&(1<<9))&&!(f&(1<<8)))candidates[n++]=u;}
   for(int i=0;i<min(n,max(0,int(w.player[P_TIER])-1));i++){int u=candidates[i],f=t.unit_flags[u],replacement=(f&(1<<6))?U_Battlecruiser2:((f&(1<<13))&&t.elite[target])?t.elite[target]:target;change_units(s,u,replacement);}
  }else{int highest=0;float value=-INFINITY;
   for(int i=0;i<c.unit_count;i++){int u=c.units[i],f=t.unit_flags[u];if(u!=U_WarpPrism&&u!=U_Blimp2&&u!=U_Observer&&u!=U_Wraith&&u!=U_VikingFighter&&u!=U_Banshee&&(f&(1<<10))&&!(f&((1<<9)|(1<<6)|(1<<8)))&&economic(t,u)>value){highest=u;value=economic(t,u);}}
   if(highest)for(int i=0;i<3;i++)if(unit_count(c,types[i])){change_units(s,types[i],highest);break;}
  }
 }
}
__device__ void Engine::hero_event(int kind,int slot,Card* sold){
 hero6_event(kind,slot,sold);
 int hero=w.hero,*h=w.hero_state,tier=w.player[P_TIER];
 switch(kind){
 case HERO_INIT:
  if(hero==17)h[H_MENGSK_COST]=8;if(hero==23)h[H_SENTRY_REMAINING]=3;if(hero==30)h[H_ABATHUR_COST]=2;if(hero==31)h[H_COLOSSUS_COST]=15;if(hero==33)w.player[P_GAS_INCOME]=0;
  if(hero==40)h[H_JUKEBOX_RESTORE_ROUND]=randint(w,13,15);
  hero_event(HERO_PREPARE);hero_event(HERO_FOURTH_START);
  if(hero==46){w.player[P_UPGRADE_CAP]++;h[H_PROGRESS]=1;}
  hero_event(HERO_ROUND_START);if(hero==9){hero_discover(5,C_HERO_RESERVE5);hero_discover(3,C_HERO_RESERVE3);}break;
 case HERO_PREPARE:
  if(hero==40&&w.round>=h[H_JUKEBOX_RESTORE_ROUND]&&!h[H_JUKEBOX_RESTORED]){h[H_USED]=0;h[H_JUKEBOX_RESTORED]=1;}
  if(hero==38)h[H_USED]=0;
  if(hero==37&&!h[H_KERRIGAN_ZERG])h[H_KERRIGAN_BUYS]=0;
  else if(hero==43)h[H_VIPER_DISCOUNT_USED]=0;
  else if(hero==38&&!h[H_LIBERATOR_DEFENDER])refreshes(w,1+(tier>=4));
  else if(hero==39)h[H_DISRUPTOR_CHARGES]=h[H_DISRUPTOR_SIX]?1:2;
  else if(hero==42){w.player[P_BLOCK_BUY]=w.round<4;if(w.round==4){Choice& choice=new_choice(C_HERO_OVERSEER);choice.return_unselected=0;for(int race:{0,2,1,3})choice_option(choice,{0,race,0,0,1,0,0,0});if(tier<3){p(w,"gv_玩家上次的升级费用")=w.player[P_TAVERN_COST];w.player[P_TIER]=3;w.player[P_TAVERN_COST]=9;emit({TAVERN_UPGRADE,0,nullptr});}}}break;
 case HERO_ROUND_START:
  if(hero==46)h[H_PROGRESS]=1;
  if(hero==22||hero==23||hero==24||hero==25||hero==28||hero==29||hero==30||hero==31||hero==32)h[H_USED]=0;
  if(hero==21)h[H_ADEPT_CHARGE]=h[H_ADEPT_READY]=0;
  if(hero==25){h[H_EVOLUTION_REFRESHES]=0;h[H_EVOLUTION_FREE]=w.round<=1?1:min(2,h[H_EVOLUTION_FREE]+1);h[H_USED]=w.round<=1;}
  else if(hero==27){h[H_SCV_USES]=0;if(w.round>1)h[H_SCV_CHARGES]=min(5,h[H_SCV_CHARGES]+1);}
  h[H_FIRST_BUY]=0;
  if(hero==1){if(w.round%2)gas(w,1);else minerals(w,1);}
  else if(hero==2){w.player[P_FREE_REFRESH]=h[H_FREE_REFRESHES]+1;w.player[P_TEMP_REFRESH]=0;minerals(w,h[H_MINERAL_BONUS]);h[H_MINERAL_BONUS]=0;}
  else if(hero==3)h[H_MIRA_TIER]=h[H_MIRA_TIER]>1?h[H_MIRA_TIER]-1:h[H_MIRA_TIER];
  else if(hero==14)h[H_PROGRESS]=0;
  else if(hero==15){h[H_USED]=h[H_DEBT];if(h[H_DEBT])w.player[P_MINERALS]=2;h[H_DEBT]=0;}
  else if(hero==16||hero==9||hero==49)h[H_USED]=0;
  else if(hero==6){bool room=false;for(int i=9;i<15;i++)room|=!w.shop[i];if(room){int first=randint(w,154,160),second=randint(w,154,159);if(second>=first)second++;Choice& c=new_choice(C_HERO_DISCOVER);c.return_unselected=0;choice_option(c,{1,first,1,0,1,0,0,0});choice_option(c,{1,second,1,0,1,0,0,0});}}break;
 case HERO_FOURTH_START:
  if(hero==34)h[H_USED]=0;else if(hero==36){h[H_USED]=0;starport(true);}else if(hero==44){if(h[H_HANSON_ZERG])gas(w,1);else if(h[H_HANSON_REWARD]){h[H_HANSON_REWARD]=0;receive_card(16);}}break;
 case HERO_ROUND_END:
  if(hero==45)h[H_PROGRESS]=0;else if(hero==47)for(int i=1;i<=8;i++)h[H_ALDARIS_DISCOUNT1+i-1]=w.player[P_FROZEN]&&w.shop[i];
  if(hero==17){if(h[H_MENGSK_COST]==0){hero_discover(tier,C_HERO_DISCOVER,true);h[H_MENGSK_COST]=8;}h[H_MENGSK_COST]=max(0,h[H_MENGSK_COST]-3);}
  if(hero==2){h[H_FREE_REFRESHES]=w.player[P_FREE_REFRESH];h[H_MINERAL_BONUS]=w.player[P_MINERALS]>0;}break;
 case HERO_EXTRA_END:if(hero==44&&!h[H_HANSON_ZERG]&&h[H_HANSON_RESEARCH2]&&w.player[P_FROZEN])w.player[P_TAVERN_COST]=fmaxf(0,w.player[P_TAVERN_COST]-1);break;
 case HERO_FOURTH_END:
  if(hero==36)starport(false);else if(hero==39){for(int i=9;i<15;i++){int id=w.shop[i];if(id&&field(t,id,IDENTITY)!=3)for(int j=0;j<field(t,id,UNITS)&&w.temporary_count<2000;j++)w.temporary_units[w.temporary_count++]=t.template_units[id*200+j];}p(w,"gv_玩家利用的临时卡牌数量")=max(0,(w.temporary_count-1)/200);}break;
 case HERO_START_INCOME:if(hero==26)minerals(w,h[H_DRILL_POINTS]/3);break;
 case HERO_ENTERED:{
  auto& c=w.board[slot];if(!c.present)break;
  if(hero==33)upgrade_discover(slot,2,40);else if(hero==37&&h[H_KERRIGAN_ZERG])upgrade_discover(slot,4,9);else if(hero==41)h[H_USED]=0;
  if(hero==3){if(c.tier>h[H_MIRA_TIER])minerals(w,1);h[H_MIRA_TIER]=c.tier;}
  else if(hero==16)grant(slot,U_Pylon,1);else if(hero==11&&c.template_id!=-1)h[H_FORGE_POINTS]=min(999,h[H_FORGE_POINTS]+1);
  else if(hero==10){h[H_ENTRY_COUNT]++;if(h[H_ENTRY_COUNT]>=10&&!h[H_ARTANIS_USED]&&!c.artanis_guard){h[H_ARTANIS_USED]=1;bool artanis=false;for(int i=0;i<c.role_count;i++)artanis|=c.roles[i].template_id==64;if(artanis){for(int u:{U_AlarakChampion,U_VorazunChampion,U_FenixChampion})grant(slot,u,1);}else{c.artanis_guard=1;c.flags=(c.flags&~(EVOLVED3|SALE_PROTECTED))|GOLD;c.identity=8;c.tier=6;c.race=2;grant(slot,U_ArtanisVoid,1);grant(slot,U_VoidPylon,1);}}}break;
 }
 case HERO_SOLD:
  if(hero==44&&!h[H_HANSON_ZERG]&&h[H_HANSON_RESEARCH5]&&sold->race==2){unsigned mask=adjacent(sold->location);for(int s=1;s<=7;s++)if(mask&(1u<<s)){bool marine=curand_uniform(&w.rng)<=.5f;grant(s,marine?U_Marine:U_Marauder,marine?2:1);}}
  if(hero==18&&sold->upgrade_count)gas(w,1);if(hero==11&&sold->template_id!=-1)h[H_FORGE_POINTS]=min(999,h[H_FORGE_POINTS]+2);break;
 case HERO_REFRESHED:
  if(hero==31)h[H_COLOSSUS_COST]=max(0,h[H_COLOSSUS_COST]-1);
  if(hero==4&&!h[H_USED]){if(++h[H_PROGRESS]>=3){h[H_USED]=1;h[H_PROGRESS]=0;hero_discover(tier);}}
  else if(hero==14){if(++h[H_PROGRESS]>=3)h[H_UPGRADED]=1;}break;
 case HERO_UPGRADED:
  if(hero==26)h[H_USED]=0;else if(hero==30)h[H_ABATHUR_COST]=max(0,h[H_ABATHUR_COST]-1);
  if(hero==33){gas(w,1);if(tier==4)h[H_STETMANN_BONUS]=1;if(h[H_STETMANN_BONUS]&&w.player[P_GAS]<w.player[P_GAS_CAP]){gas(w,1);h[H_STETMANN_BONUS]=0;}}
  else if(hero==37&&!h[H_KERRIGAN_ZERG])refreshes(w,1);
  else if(hero==38&&!h[H_LIBERATOR_DEFENDER]&&tier==4)refreshes(w,1);
  else if(hero==39&&tier==6)h[H_DISRUPTOR_SIX]=1;
  else if(hero==41)emit({ROUND_END,0,nullptr});
  else if(hero==44&&!h[H_HANSON_ZERG]&&(tier==2||tier==4||tier==6)){h[H_HANSON_PENDING]++;hanson_menu();}
  if(hero==5||hero==4)h[H_USED]=0;
  if(hero==9){if(tier==2||tier==4)w.player[P_TAVERN_COST]++;if(tier==3||tier==5){int received=tier==3?H_RECEIVED3:H_RECEIVED5,reserved=tier==3?H_RESERVED3:H_RESERVED5;if(!h[received]&&h[reserved]){receive_card(h[reserved]);h[received]=1;}}}break;
 case HERO_EXTRA_UPGRADE:if(hero==44&&!h[H_HANSON_ZERG]&&h[H_HANSON_RESEARCH4]){int tier=min(6,int(w.player[P_MINERALS]));if(tier>0){minerals(w,-w.player[P_MINERALS]);hero_discover(tier,C_HERO_DISCOVER,false,false);}}break;
 case HERO_TRIPLED:if(hero==21)h[H_ADEPT_READY]=1;break;
 case HERO_AFTER_CHOICE:if(hero==44&&!h[H_HANSON_ZERG])hanson_menu();break;
 }
}
__device__ void Engine::core_purchase(int id,int slot){
 if(slot>=1&&slot<=8&&!w.shop[slot]){if(w.hero_state[H_PROGRESS])minerals(w,1);set_good(w,slot,draw(w,t,w.player[P_TIER],1u<<field(t,id,RACE)));}
}
__device__ void Engine::hero_bought(bool triple,int id,bool discount,int shop_slot){
 if(w.hero==55)w.hero_state[H_USED]=0;
 int* h=w.hero_state;
 if(w.hero==45&&!(w.selection.active&&w.selection.shop_slot==shop_slot&&w.selection.deploy_template==id))core_purchase(id,shop_slot);
 if(w.hero==21&&!triple){h[H_ADEPT_READY]=0;if(++h[H_ADEPT_CHARGE]==2)h[H_ADEPT_READY]=1;}
 if(w.hero==14&&(h[H_UPGRADED]||!h[H_FIRST_BUY])){h[H_FIRST_BUY]=1;w.player[P_FROZEN]=0;emit({REFRESH_PRE,0,nullptr});hero_event(HERO_REFRESHED);deal_shop(w,t);emit({REFRESH_POST,0,nullptr});}
 if(w.hero==43){if(!w.hero_purchased[id]&&discount)h[H_VIPER_DISCOUNT_USED]=1;w.hero_purchased[id]=1;}
 else if(w.hero==37&&!h[H_KERRIGAN_ZERG]){if(++h[H_KERRIGAN_BUYS]==5){h[H_KERRIGAN_ZERG]=1;w.player[P_GAS_CAP]-=6;gas(w,-6);for(int s=1;s<=7;s++)if(live(w.board[s])&&w.board[s].template_id>0){int id=w.board[s].template_id;for(int j=0;j<field(t,id,UNITS);j++)grant(s,t.template_units[id*200+j],1);}}}
}
__device__ int Engine::purchase_price(int id,bool triple,int shop_slot)const{
 int discount=0;const int* h=w.hero_state;
 if(w.hero==47&&shop_slot>=1&&shop_slot<=8)discount=h[H_ALDARIS_DISCOUNT1+shop_slot-1];
 else if(w.hero==38)discount=h[H_LIBERATOR_DEFENDER]?1:-1;
 else if(w.hero==43)discount=!h[H_VIPER_DISCOUNT_USED]&&!w.hero_purchased[id];
 else if(w.hero==21)discount=2*h[H_ADEPT_READY];else if(w.hero==7)discount=targeted(id);
 return max(0,int(w.player[triple?P_TRIPLE_PRICE:P_PRICE])-discount);
}
}
