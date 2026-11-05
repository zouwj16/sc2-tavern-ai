#pragma once
#include "hero_events.cuh"
namespace tavern {
__device__ unsigned Engine::hero_targets()const{
 if(w.hero>=50)return hero6_targets();
 unsigned mask=0;const int* h=w.hero_state;int stage=h[H_STAGE];
 for(int s=1;s<=7;s++){const auto& c=w.board[s];bool include=false;
  if(w.hero==49){
   if(c.present&&!(c.flags&GOLD)){
    if(stage==16){int source=h[H_SOURCE];const auto& a=w.board[source];include=a.present&&!(a.flags&GOLD)&&abs(s-source)==1&&c.race!=a.race;}
    else for(int j:{s-1,s+1})if(j>=1&&j<=7){const auto& b=w.board[j];include|=b.present&&!(b.flags&GOLD)&&c.race!=b.race;}
   }
  }
  else if(w.hero==46)include=c.present&&c.upgrade_count<w.player[P_UPGRADE_CAP];
  else if(w.hero==34)include=live(c)&&c.race==0;
  else if(w.hero==35){if(live(c)&&c.behavior!=FACTORY)for(int j=0;j<c.unit_count;j++){int f=t.unit_flags[c.units[j]];include|=(f&(1<<3))&&!(f&(1<<8));}}
  else if(w.hero==27)include=c.present&&c.race==0&&(unit_count(c,U_TechLab)||unit_count(c,U_Reactor));
  else if(w.hero==28)include=c.present&&c.template_id>0&&c.tier<=3;
  else if(w.hero==29){if(c.present)for(int j=1;j<=7;j++)include|=j!=s&&w.board[j].present&&w.board[j].template_id!=-1;}
  else if(w.hero==30)include=c.present&&c.tier>=1&&c.tier<=6&&(c.tier==6||w.player[P_MINERALS]>=h[H_ABATHUR_COST]);
  else if(w.hero==32||w.hero==24)include=c.present;
  else if(w.hero==23)include=c.present&&c.template_id>0&&c.tier<5;
  else include=(stage==4&&s!=h[H_SOURCE])||((stage==1||stage==2||stage==3)&&c.present&&(stage!=1||(!(c.flags&GOLD)&&c.tier<6))&&(stage!=2||c.unit_count<200));
  if(include)mask|=1u<<s;
 }return mask;
}
__device__ bool Engine::hero_available()const{
 if(w.hero>=50)return hero6_available();
 int hero=w.hero;const int* h=w.hero_state;float money=w.player[P_MINERALS];
 if(hero==49)return !h[H_USED]&&hero_targets();
 if(hero>=45){if(h[H_USED])return false;return hero==45||hero==48||(hero==46&&hero_targets());}
 if(hero==35)return hero_targets();if(hero==36)return !h[H_USED]&&w.round<TRAINING_ROUNDS;
 if(hero==39){if(!h[H_DISRUPTOR_CHARGES])return false;for(int i=9;i<15;i++){int id=w.shop[i];if(id>0&&field(t,id,TIER)>=1&&field(t,id,TIER)<=6&&field(t,id,IDENTITY)!=3)return true;}return false;}
 if(hero==27)return h[H_SCV_CHARGES]>0&&h[H_SCV_USES]<2&&hero_targets();
 if(hero==17){if(money<h[H_MENGSK_COST])return false;for(int s=1;s<=7;s++)if(w.board[s].present)for(int i=0;i<MENGSK_CONVERSION_COUNT;i++)if(unit_count(w.board[s],MENGSK_CONVERSIONS[i][0]))return true;return false;}
 if(h[H_USED])return false;
 if(hero==43)return w.player[P_TIER]>=4;
 if(hero==40)return w.player[P_TIER]>=2;
 if(hero==41||hero==38||hero==19||hero==15)return true;
 if(hero==34||hero==28||hero==29||hero==30||hero==32)return hero_targets();
 if(hero==25)return w.round>1;if(hero==26)return money>0;if(hero==31)return money>=h[H_COLOSSUS_COST];
 if(hero==22||hero==5)return money>=2;
 if(hero==23){if(money<3||h[H_SENTRY_REMAINING]<=0||!hero_targets())return false;for(int i=9;i<15;i++)if(!w.shop[i])return true;return false;}
 if(hero==24){if(money<2||!hero_targets())return false;for(int id=1;id<TEMPLATE_COUNT;id++)if(w.remaining[id]&&field(t,id,TIER)==w.player[P_TIER])for(int j=0;j<field(t,id,UNITS);j++)if(!(t.unit_flags[t.template_units[id*200+j]]&(1<<8)))return true;return false;}
 if(hero==16){if(money<1)return false;for(int s=1;s<=7;s++)if(w.board[s].present&&w.board[s].unit_count<200)return true;}
 if(hero==8){for(int s=1;s<=7;s++)if(w.board[s].present&&!(w.board[s].flags&GOLD)&&w.board[s].tier<6)return true;}
 if(hero==9)return slots();return false;
}
__device__ void Engine::hero_activate(){
 if(w.hero>=50){hero6_activate();return;}
 int hero=w.hero,*h=w.hero_state,tier=w.player[P_TIER];
 switch(hero){
 case 5:minerals(w,-2);h[H_USED]=1;hero_discover(tier,C_HERO_DISCOVER,true);break;
 case 8:h[H_STAGE]=1;break;case 9:h[H_STAGE]=3;break;case 16:h[H_STAGE]=2;break;
 case 15:minerals(w,w.player[P_MINERAL_CAP]);h[H_USED]=h[H_DEBT]=1;break;
 case 17:for(int s=1;s<=7;s++)if(w.board[s].present)for(int i=0;i<MENGSK_CONVERSION_COUNT;i++)if(unit_count(w.board[s],MENGSK_CONVERSIONS[i][0])){change_units(s,MENGSK_CONVERSIONS[i][0],MENGSK_CONVERSIONS[i][1]);break;}minerals(w,-h[H_MENGSK_COST]);h[H_MENGSK_COST]=8;break;
 case 19:{h[H_USED]=1;Choice& c=new_choice(C_HERO_CYCLONE);c.return_unselected=0;for(int race=0;race<4;race++)if(h[H_EXCLUDED_RACE]!=race+1)choice_option(c,{0,race,0,0,1,0,0,0});break;}
 case 22:{minerals(w,-2);h[H_USED]=1;int level=max(1,tier-1);prepare_discover(-1,level,level);Choice& c=new_choice(C_HERO_DISCOVER);c.return_unselected=0;for(int i=1;i<=(tier>=4?3:2);i++){int id=take_discover(i);if(id)choice_option(c,{1,id,1,0,1,0,0,0});}if(!c.count)close_choice(c.id);break;}
 case 23:h[H_STAGE]=5;break;case 24:h[H_STAGE]=6;break;
 case 25:evolution_menu();h[H_USED]=1;break;
 case 26:{int amount=min(5,int(w.player[P_MINERALS]));h[H_DRILL_POINTS]=min(12,h[H_DRILL_POINTS]+amount);minerals(w,-amount);h[H_USED]=1;break;}
 case 27:h[H_STAGE]=7;break;case 28:h[H_STAGE]=8;break;case 29:h[H_STAGE]=9;break;case 30:h[H_STAGE]=10;break;
 case 31:for(int s=1;s<=8;s++)if(w.shop[s]){colossus_receive(w.shop[s]);bool room=false;for(int i=9;i<15;i++)room|=!w.shop[i];clear_good(w,t,s,room);}minerals(w,-h[H_COLOSSUS_COST]);h[H_COLOSSUS_COST]=13;h[H_USED]=1;break;
 case 32:h[H_STAGE]=11;break;case 34:h[H_STAGE]=12;break;case 35:h[H_STAGE]=13;break;
 case 36:{Choice& c=new_choice(C_HERO_STARPORT);c.return_unselected=0;for(int i=0;i<4;i++)choice_option(c,{0,i,0,0,i!=h[H_STARPORT_MODE],0,0,0});break;}
 case 38:h[H_LIBERATOR_DEFENDER]=1-h[H_LIBERATOR_DEFENDER];w.player[P_BLOCK_REFRESH]=w.player[P_BLOCK_DEAL]=h[H_LIBERATOR_DEFENDER];if(!h[H_LIBERATOR_DEFENDER])refreshes(w,1+(tier>=4));h[H_USED]=1;break;
 case 39:for(int s=9;s<15;s++){int id=w.shop[s],level=field(t,id,TIER);if(id&&level>=1&&level<=6&&field(t,id,IDENTITY)!=3){clear_good(w,t,s,true);set_good(w,s,draw(w,t,-level));}}h[H_DISRUPTOR_CHARGES]--;break;
 case 40:{Choice& c=new_choice(C_HERO_JUKEBOX_TIER);c.return_unselected=0;for(int i=1;i<=tier;i++)choice_option(c,{0,i,0,0,i==tier,0,0,0});h[H_USED]=1;break;}
 case 41:if(tier>1){w.player[P_TIER]=1;w.player[P_TAVERN_COST]=6;}w.player[P_FROZEN]=0;emit({REFRESH_PRE,0,nullptr});deal_shop(w,t);emit({REFRESH_POST,0,nullptr});h[H_USED]=1;break;
 case 43:while(tier>1&&curand_uniform(&w.rng)>=.5f)tier--;{int id=draw(w,t,-tier);if(id)receive_card(id);}h[H_USED]=1;break;
 case 45:h[H_USED]=h[H_PROGRESS]=1;break;
 case 46:h[H_STAGE]=14;break;
 case 48:h[H_USED]=1;w.player[P_TAVERN_COST]=fmaxf(0,w.player[P_TAVERN_COST]-6);break;
 case 49:h[H_STAGE]=15;break;
 }
}
__device__ void Engine::hero_select(int slot){
 if(w.hero>=50){hero6_select(slot);return;}
 int hero=w.hero,*h=w.hero_state;auto& c=w.board[slot];
 if(hero<=16){int stage=h[H_STAGE];if(stage==3){h[H_SOURCE]=slot;h[H_STAGE]=4;return;}
  if(stage==4){int source=h[H_SOURCE];Card temp=w.board[source];w.board[source]=w.board[slot];w.board[slot]=temp;for(int s:{source,slot})if(w.board[s].present)w.board[s].location=s;
   const int offsets[]={position_key("gv_StopAnyPylonEffect"),position_key("gv_StopVoidPylonEffect"),position_key("gv_献祭卡牌额外资源"),position_key("gv_献祭生命值"),position_key("gv_空降计数器"),position_key("gv_泽拉图记录卡牌模板")};for(int offset:offsets){float v=w.positions[offset+source];w.positions[offset+source]=w.positions[offset+slot];w.positions[offset+slot]=v;}
  }else if(stage==2){if(grant(slot,U_VoidPylon,2))minerals(w,-1);}
  else if(stage==1){c.flags|=GOLD;Choice& choice=new_choice(C_HERO_RAYNOR,slot);choice.return_unselected=0;for(int i=1;i<=2;i++)choice_option(choice,{0,i,0,0,1,0,0,0});}h[H_USED]=1;
 }else switch(hero){
 case 49:if(h[H_STAGE]==15){h[H_SOURCE]=slot;h[H_STAGE]=16;return;}combine(slot,h[H_SOURCE]);h[H_USED]=1;break;
 case 23:minerals(w,-3);h[H_SENTRY_REMAINING]--;receive_card(c.template_id);h[H_USED]=1;break;
 case 24:{int tier=w.player[P_TIER],id=0;bool any=false;while(!any){id=draw(w,t,-tier);return_card(w,t,id);for(int j=0;j<field(t,id,UNITS);j++)any|=!(t.unit_flags[t.template_units[id*200+j]]&(1<<8));}for(int j=0;j<field(t,id,UNITS);j++){int u=t.template_units[id*200+j];if(!(t.unit_flags[u]&(1<<8)))grant(slot,u,1);}minerals(w,-2);h[H_USED]=1;break;}
 case 27:change_addon(slot);h[H_SCV_CHARGES]--;h[H_SCV_USES]++;break;
 case 28:for(int i=9;i<15;i++)if(!w.shop[i]){set_good(w,i,c.template_id);break;}if(golden(c))for(int i=0;i<2;i++)return_card(w,t,c.template_id);remove_card(slot,false);h[H_USED]=1;break;
 case 29:{int cursor=bounded(w,7);uint16_t removed[200],before[200];int count=c.unit_count,n=0;for(int i=0;i<count;i++)before[i]=c.units[i];for(int i=0;i<count;i++){int u=before[i];if(u==U_Reactor||u==U_TechLab||u==U_TechReactor||u==U_Pylon||u==U_VoidPylon)continue;removed[n++]=u;int f=t.unit_flags[u];if((f&(1<<2))&&!(f&(1<<8))){do{cursor=cursor%7+1;}while(cursor==slot||!w.board[cursor].present||w.board[cursor].template_id==-1);grant(cursor,u,1);}}for(int i=0;i<n;i++)remove_unit(slot,removed[i]);h[H_USED]=1;break;}
 case 30:{int tier=min(6,c.tier+1);if(c.tier==6)w.player[P_TAVERN_COST]=fmaxf(0,w.player[P_TAVERN_COST]-2);else{minerals(w,-h[H_ABATHUR_COST]);h[H_ABATHUR_COST]=2;}remove_card(slot);hero_discover(tier,C_HERO_DISCOVER,false,false);h[H_USED]=1;break;}
 case 32:{Choice& choice=new_choice(C_HERO_VIKING,slot);choice.return_unselected=0;for(int i=1;i<=3;i++)choice_option(choice,{0,i,0,0,i!=3||c.tier>0,0,0,0});break;}
 case 34:remove_unit(slot,U_Reactor,-1);c.template_id=-3;c.identity=8;c.race=1;c.flags=(c.flags&~(EVOLVED3|SALE_PROTECTED))|GOLD;c.behavior=INFECTED;c.role_count=c.dark_container=c.war_pig_warps=0;h[H_USED]=1;break;
 case 35:{int i=0;while(i<c.unit_count){int f=t.unit_flags[c.units[i]];if((f&(1<<3))&&!(f&(1<<8))){c.units[i]=c.units[--c.unit_count];int factory=0;for(int s=1;s<=7;s++)if(live(w.board[s])&&w.board[s].behavior==FACTORY){factory=s;break;}
    if(!factory)for(int s=1;s<=7;s++)if(!w.board[s].present){factory=s;auto& card=w.board[s];card={};card.present=1;card.template_id=-2;card.race=0;card.identity=9;card.location=s;card.instance_id=++w.next_board_id;card.flags=GOLD;card.behavior=FACTORY;w.player[P_LAST_ENTERED]=s;pos(w,"gv_献祭卡牌额外资源",s)=pos(w,"gv_献祭生命值",s)=pos(w,"gv_StopAnyPylonEffect",s)=pos(w,"gv_StopVoidPylonEffect",s)=0;grant(s,U_TechLab,1);break;}if(factory)grant(factory,U_Part,1);
   }else i++;}break;}
 case 46:{Choice& choice=new_choice(C_HERO_ORACLE,c.instance_id,F_HERO_CANCEL);choice.return_unselected=0;for(int u:{4,6,8})choice_option(choice,{4,u,c.instance_id,0,1,0,0,0});choice_option(choice,{0,1,0,0,1,O_NEXT,0,0});h[H_USED]=1;break;}
 }
 h[H_STAGE]=h[H_SOURCE]=0;
}
__device__ void Engine::hero_upgrade_options(Choice& choice,int slot){
 auto& c=w.board[slot];
 if(w.hero==44&&w.hero_state[H_HANSON_ZERG]){for(int u:{20,21,23,22,24})choice_option(choice,{4,u,c.instance_id,1,1,0,0,0});return;}
 const int starts[]={10,20,15,25,4,37,38,41,41},ends[]={14,24,19,36,9,37,40,40,40};
 int pools[9][40],sizes[9]={};for(int k=0;k<9;k++)for(int u=starts[k];u<=ends[k];u++)if(!has_upgrade(c,u))pools[k][sizes[k]++]=u;
 int kind=c.race<3?c.race:c.subtype==2?6:c.subtype==4?5:c.subtype==3?7:c.subtype==5?8:3;
 int categories[4]={kind,3,3,3};if(!c.upgrade_count){categories[1]=kind;if(kind==6)categories[2]=kind;}
 int values[4];for(int i=0;i<4;i++){int k=categories[i];if(!sizes[k])k=3;int pick=bounded(w,sizes[k]);values[3-i]=pools[k][pick];pools[k][pick]=pools[k][--sizes[k]];}
 for(int u:values)choice_option(choice,{4,u,c.instance_id,1,1,0,0,0});
}
}
