#pragma once
#include "hero_menus.cuh"
namespace tavern {
constexpr int SCIENCE_VESSEL_HERO=51;
__device__ bool Engine::thor_option(int slot,int id)const{
 const auto& c=w.board[slot];if(!field(t,id,PRESENT)||id==128||field(t,id,TIER)!=c.tier||field(t,id,RACE)!=c.race||field(t,id,PACK)!=1||field(t,id,IDENTITY)==2||field(t,id,IDENTITY)==4)return false;
 return c.behavior!=NORMAL||c.role_count!=1||c.roles[0].variant_count>0||THOR_EFFECT_GROUP[id]!=THOR_EFFECT_GROUP[c.roles[0].template_id];
}
__device__ unsigned Engine::hero6_targets()const{
 unsigned mask=0;for(int s=1;s<=7;s++)if(live(w.board[s])){
  if(w.hero==59||w.hero==57)mask|=1u<<s;
  else if(w.hero==53&&w.board[s].tier>=1&&w.board[s].tier<=5){for(int id=1;id<TEMPLATE_COUNT;id++)if(thor_option(s,id)){mask|=1u<<s;break;}}
  else if(w.hero==61)for(int j=1;j<=7;j++)if(j!=s&&live(w.board[j])&&unit_count(w.board[j],U_Supplicant)>=4){mask|=1u<<s;break;}
 }return mask;
}
__device__ bool Engine::hero6_adun_usable(int index)const{
 const int* offer=w.hero_catalog[w.hero_offers[index]];if(offer[2]>w.hero_state[H_ADUN_FRAGMENTS])return false;
 if(offer[0]==1)return true;for(int s=1;s<=7;s++)if(live(w.board[s])&&w.board[s].upgrade_count<w.player[P_UPGRADE_CAP]&&upgrade_eligible(w.board[s],offer[1]))return true;return false;
}
__device__ bool Engine::hero6_available()const{
 int hero=w.hero;const int* h=w.hero_state;
 if(hero==50)return h[H_GHOST_CHANGED_ROUND]!=w.round;
 if(hero==60){for(int i=0;i<5;i++)if(hero6_adun_usable(i))return true;return w.player[P_GAS]>=1;}
 if(hero==61)return hero6_targets();
 if(hero==54)return h[H_FIREBAT_USES]<6&&slots();
 if(hero==52||hero==58||hero==62||hero==63||h[H_USED])return false;
 if(hero==56)return true;
 if(hero==SCIENCE_VESSEL_HERO){bool sample=false;for(int s=1;s<=7;s++)sample|=w.board[s].present&&w.board[s].template_id==-10;return h[H_SCIENCE_USES]>0&&(sample||__popc(slots())<7);}
 if(hero==59)return h[H_RAVAGER_CHARGES]>0&&hero6_targets();
 if(hero==55){if(h[H_MEDIVAC_COUNT]>=500)return false;for(int s=1;s<8;s++)if(w.shop[s])return true;return false;}
 if(hero==57){if(slots())return true;for(int s=1;s<15;s++)if(w.shop[s])return true;return false;}
 return hero==53&&hero6_targets();
}
__device__ void Engine::hero6_adun_refresh(int index){
 int& cursor=w.hero_state[H_ADUN_CURSOR];w.hero_offers[index]=cursor%50;cursor=(cursor+1)%50;
}
__device__ void Engine::hero6_adun(){
 Choice& c=new_choice(C_HERO_ADUN);c.return_unselected=0;bool any=false;
 for(int i=0;i<5;i++){const int* offer=w.hero_catalog[w.hero_offers[i]];bool allow=hero6_adun_usable(i);any|=allow;choice_option(c,{offer[0]==1?2:3,offer[1],i,0,allow,0,0,0});}
 if(w.player[P_GAS]>=1){choice_option(c,{0,0,0,0,1,0,0,0});any=true;}
 if(!any){c.options[0].accepts_mouse=1;c.options[0].boolean=1;}
}
__device__ void Engine::hero6_thor(int slot,int start){
 int values[TEMPLATE_COUNT],n=0;for(int id=1;id<TEMPLATE_COUNT;id++)if(thor_option(slot,id))values[n++]=id;
 bool more=n-start>10;int end=more?start+9:n;Choice& c=new_choice(C_HERO_THOR,slot);c.return_unselected=0;
 for(int i=start;i<end;i++)choice_option(c,{2,values[i],0,0,1,0,0,0});if(more)choice_option(c,{0,end,0,0,1,O_NEXT,0,0});
}
__device__ void Engine::hero6_activate(){
 int hero=w.hero,*h=w.hero_state;
 if(hero==50){h[H_GHOST_EMP]=1-h[H_GHOST_EMP];h[H_GHOST_CHANGED_ROUND]=w.round;}
 else if(hero==56){h[H_USED]=1;h[H_OVERLORD_ENTRY_SPENT]=h[H_OVERLORD_SALE_SPENT]=0;}
 else if(hero==SCIENCE_VESSEL_HERO){int s=0;for(int j=1;j<=7;j++)if(w.board[j].present&&w.board[j].template_id==-10){s=j;break;}if(!s){s=1;while(w.board[s].present)s++;auto& c=w.board[s];c={};c.present=1;c.template_id=-10;c.tier=1;c.race=3;c.identity=5;c.flags=GOLD;c.location=s;c.instance_id=++w.next_board_id;}for(int i=0;i<h[H_SCIENCE_COUNT];i++)if(w.hero_units[i])grant(s,w.hero_units[i],1);h[H_SCIENCE_USES]--;h[H_USED]=1;}
 else if(hero==54){float value=0;for(int s=1;s<=7;s++)if(live(w.board[s]))value+=card_value(s);for(int s=1;s<=7;s++)remove_card(s);for(int i=0,n=int(value)/2000;i<n;i++){prepare_discover(-1,5,5);Choice& c=new_choice();for(int j=1;j<=3;j++){int id=take_discover(j);if(id)choice_option(c,{1,id,1,0,1,0,0,0});}if(!c.count)close_choice(c.id);}h[H_FIREBAT_USES]++;}
 else if(hero==55){Choice& c=new_choice(C_HERO_MEDIVAC_LOAD);c.return_unselected=0;for(int s=1;s<8;s++)if(w.shop[s])choice_option(c,{2,w.shop[s],s,0,1,0,0,0});}
 else if(hero==60)hero6_adun();
 else if(hero==57){Choice& c=new_choice(C_HERO_EXPLODE_ZONE);c.return_unselected=0;if(slots())choice_option(c,{0,1,0,0,1,0,0,0});for(int group=2;group<=3;group++){bool any=false;for(int s=group==2?1:9;s<(group==2?9:15);s++)any|=bool(w.shop[s]);if(any)choice_option(c,{0,group,0,0,1,0,0,0});}}
 else h[H_STAGE]=hero==53?17:hero==59?18:19;
}
__device__ void Engine::hero6_select(int slot){
 int hero=w.hero,*h=w.hero_state;h[H_STAGE]=h[H_SOURCE]=0;
 if(hero==53)hero6_thor(slot);
 else if(hero==59){h[H_RAVAGER_CHARGES]--;h[H_USED]=1;for(int kind:{SELF_ENTER,ROUND_START,ROUND_END})emit({kind,slot,nullptr},1u<<slot);}
 else if(hero==61){unsigned sources=0;for(int s=1;s<=7;s++)if(live(w.board[s])){if(s!=slot&&unit_count(w.board[s],U_Supplicant)>=4)sources|=1u<<s;remove_unit(s,U_Supplicant,-1);}take_cards(slot,sources);}
 else if(hero==57){minerals(w,max(1,min(int(card_value(slot))/500,w.board[slot].tier*2)));h[H_USED]=1;remove_card(slot);}
}
__device__ void Engine::hero6_choose(Choice& c,const Option& o){
 int* h=w.hero_state;
 switch(c.purpose){
 case C_HERO_THOR:{if(o.kind==0){hero6_thor(c.linked,o.value);break;}auto& card=w.board[c.linked];card.behavior=NORMAL;card.role_count=1;card.roles[0]={o.value,0,{}};for(int i=0;i<21;i++)card.custom[i]=0;if(card.template_id==20)card.identity=5;h[H_USED]=1;emit({SELF_ENTER,c.linked,nullptr},1u<<c.linked);break;}
 case C_HERO_EXPLODE_ZONE:if(o.value==1)h[H_STAGE]=20;else{Choice& next=new_choice(o.value==2?C_HERO_EXPLODE_SHOP:C_HERO_EXPLODE_RESERVE);next.return_unselected=0;for(int s=o.value==2?1:9;s<(o.value==2?9:15);s++)if(w.shop[s])choice_option(next,{2,w.shop[s],s,0,1,0,0,0});}break;
 case C_HERO_EXPLODE_SHOP:case C_HERO_EXPLODE_RESERVE:{int tier=field(t,o.value,TIER);float value=0;for(int j=0;j<field(t,o.value,UNITS);j++)value+=economic(t,t.template_units[o.value*200+j]);minerals(w,max(1,min(int(value)/500,tier*2)));h[H_USED]=1;if(c.purpose==C_HERO_EXPLODE_SHOP)h[H_INFESTED_COOLDOWN]+=1;clear_good(w,t,o.affected,true);break;}
 case C_HERO_MEDIVAC_LOAD:w.hero_stock[h[H_MEDIVAC_COUNT]++]=o.value;clear_good(w,t,o.affected,true);h[H_USED]=1;break;
 case C_HERO_MEDIVAC_BUY:{int n=0;bool removed=false;for(int i=0;i<h[H_MEDIVAC_COUNT];i++){int id=w.hero_stock[i];bool drop=false;if(o.kind==0){for(int j=0;j<c.count;j++)drop|=c.options[j].kind==1&&c.options[j].value==id;}else if(!removed&&id==o.value){removed=drop=true;}if(!drop)w.hero_stock[n++]=id;}h[H_MEDIVAC_COUNT]=n;if(o.kind==0)minerals(w,2);break;}
 case C_HERO_ADUN:if(o.boolean)break;if(o.kind==0){gas(w,-1);for(int i=0;i<5;i++)hero6_adun_refresh(i);hero6_adun();}else{const int* offer=w.hero_catalog[w.hero_offers[o.affected]];h[H_ADUN_FRAGMENTS]-=offer[2];if(offer[0]==1)receive_card(offer[1]);else for(int s=1;s<=7;s++)if(live(w.board[s]))add_upgrade(s,offer[1]);hero6_adun_refresh(o.affected);}break;
 }
}
__device__ void Engine::outlaw_event(int slot,Event e){
 if(e.kind!=ENTER_PRE&&e.kind!=REFRESH_PRE&&e.kind!=MISSION_SELF)return;
 auto& c=w.board[slot];int stage=min(c.custom[24],7);if(stage<1)return;
 const int thresholds[]={4,2,4,6,4,6,4};int index=stage-1;
 if(e.kind==MISSION_SELF){if(c.custom[index]<thresholds[index])return;}
 else if(e.kind==ENTER_PRE||e.kind==REFRESH_PRE){
 bool entry=e.kind==ENTER_PRE,refresh=e.kind==REFRESH_PRE;
 if(refresh&&(stage==1||stage==3||stage==4)||entry&&(stage==2||stage>=5))mission(slot,index,thresholds[index]);return;
 }else return;
 c.custom[index]=0;c.custom[24]=min(7,stage+1);c.tier=min(7,stage+1);
 if(stage==1){w.player[P_TAVERN_COST]=fmaxf(0,w.player[P_TAVERN_COST]-4);grant(slot,U_Reactor,1);}
 else if(stage==2)grant(slot,U_Marine,4);
 else if(stage==3||stage==4){if(stage==3)add_upgrade(slot,10);receive_card(draw(w,t,-int(w.player[P_TIER])));}
 else if(stage==5){minerals(w,4);grant(slot,U_SiegeTank,2);}else if(stage==6)grant(slot,U_Odin,1);else grant(slot,U_ThorAP2,1);
}
__device__ void Engine::hero6_event(int kind,int slot,Card* sold){
 int hero=w.hero,*h=w.hero_state;
 if(kind==HERO_INIT){
  if(hero==SCIENCE_VESSEL_HERO)h[H_SCIENCE_USES]=2;else if(hero==59)h[H_RAVAGER_CHARGES]=1;else if(hero==62)h[H_ZERATUL_REQUIRED]=3;
  else if(hero==52){minerals(w,-3);enter_card(151,1);auto& c=w.board[1];c.behavior=OUTLAW;c.role_count=0;for(int i=0;i<21;i++)c.custom[i]=0;c.custom[24]=1;}
  else if(hero==60){for(int i=0;i<50;i++){int id=i<35?draw(w,t,-randint(w,2,6)):randint(w,4,40);w.hero_catalog[i][0]=i<35?1:3;w.hero_catalog[i][1]=id;w.hero_catalog[i][2]=i<35?field(t,id,TIER)*3:30;if(i<35)return_card(w,t,id);}for(int i=0;i<50;i++){int j=bounded(w,50);for(int k=0;k<3;k++){int v=w.hero_catalog[i][k];w.hero_catalog[i][k]=w.hero_catalog[j][k];w.hero_catalog[j][k]=v;}}for(int i=0;i<5;i++)w.hero_offers[i]=i;h[H_ADUN_CURSOR]=5;}
 }
 else if(kind==HERO_PREPARE){if(hero==57){h[H_USED]=h[H_INFESTED_COOLDOWN]>0;h[H_INFESTED_COOLDOWN]=max(0,h[H_INFESTED_COOLDOWN]-1);}else if(hero==59)h[H_USED]=0;}
 else if(kind==HERO_ROUND_START){
  if(hero==64&&__popc(slots())>=6){
   for(int pass=0;pass<2;pass++){int target=0,best=0;
    for(int s=1;s<=7;s++)if(live(w.board[s])){const auto& c=w.board[s];int value=int(pos(w,"gv_献祭卡牌额外资源",s));
     for(int i=0;i<c.unit_count;i++)value+=int(economic(t,c.units[i]));
     if(!target||(pass?value<best:value>best)){target=s;best=value;}}
    remove_card(target);
   }minerals(w,12);
  }
  if(hero==SCIENCE_VESSEL_HERO||hero==55||hero==56)h[H_USED]=0;
  if(hero==56)h[H_OVERLORD_ENTRY_SPENT]=h[H_OVERLORD_SALE_SPENT]=1;else if(hero==62)h[H_ZERATUL_STREAK]=0;
  else if(hero==55&&h[H_MEDIVAC_COUNT]){int unique[TEMPLATE_COUNT],n=0;for(int i=0;i<h[H_MEDIVAC_COUNT];i++){int id=w.hero_stock[i];bool seen=false;for(int j=0;j<n;j++)seen|=unique[j]==id;if(!seen)unique[n++]=id;}for(int i=0;i<n;i++){int j=bounded(w,n),v=unique[i];unique[i]=unique[j];unique[j]=v;}Choice& c=new_choice(C_HERO_MEDIVAC_BUY,0,F_MEDIVAC_DECLINE);c.return_unselected=0;for(int i=0;i<min(n,5);i++)choice_option(c,{1,unique[i],1,0,1,0,0,0});choice_option(c,{0,0,0,0,1,0,0,0});minerals(w,-2);}
 }
 else if(kind==HERO_ROUND_END){
  if(hero==61){for(int s=1;s<=7;s++)if(live(w.board[s])&&w.board[s].template_id!=-1)grant(s,U_Supplicant,w.board[s].tier==6?2:1);}
  else if(hero==63){const int units[]={U_HybridReaver,U_HybridNemesis,U_HybridDestroyer,U_HybridBehemoth2,U_HybridDominatorVoid,U_HybridGeneral};for(int tier=1;tier<=6;tier++){unsigned mask=0;int races[3]={},n=0;for(int s=1;s<=7;s++)if(live(w.board[s])&&w.board[s].tier==tier&&w.board[s].race<3){n++;races[w.board[s].race]++;mask|=1u<<s;}for(int i=0,count=min(n/2,n-max(races[0],max(races[1],races[2])));i<count;i++){int s=__ffs(mask)-1;mask&=~(1u<<s);grant(s,units[tier-1],1);}}}
 }
 else if(kind==HERO_ENTERED){auto& c=w.board[slot];
  if(hero==SCIENCE_VESSEL_HERO&&h[H_SCIENCE_USES]&&h[H_SCIENCE_COUNT]<200){int u=0;float best=-INFINITY;for(int i=0;i<c.unit_count;i++)if(!(t.unit_flags[c.units[i]]&(1<<8))&&economic(t,c.units[i])>best){u=c.units[i];best=economic(t,u);}w.hero_units[h[H_SCIENCE_COUNT]++]=u;}
  else if(hero==56&&!h[H_OVERLORD_ENTRY_SPENT]){int kinds[200],n=0;for(int i=0;i<c.unit_count;i++)if(!(t.unit_flags[c.units[i]]&(1<<8)))kinds[n++]=c.units[i];int count=min((n+4)/5,200-c.unit_count);if(n)for(int i=0;i<count;i++){int j=randint(w,i,n-1),u=kinds[i];kinds[i]=kinds[j];kinds[j]=u;grant(slot,kinds[i],1);}h[H_OVERLORD_ENTRY_SPENT]=1;}
  else if(hero==62){int race=c.race;bool eligible=c.tier>=3&&!h[H_ZERATUL_DONE0+race];h[H_ZERATUL_STREAK]=eligible&&race==h[H_ZERATUL_RACE]?h[H_ZERATUL_STREAK]+1:int(eligible);h[H_ZERATUL_RACE]=race;if(eligible&&h[H_ZERATUL_STREAK]>=h[H_ZERATUL_REQUIRED]){h[H_ZERATUL_DONE0+race]=1;h[H_ZERATUL_STREAK]=0;h[H_ZERATUL_REQUIRED]+=2;prepare_discover(race,w.player[P_TIER],w.player[P_TIER]);Choice& choice=new_choice();for(int i=1;i<=3;i++){int id=take_discover(i);if(id)choice_option(choice,{1,id,1,0,1,0,0,0});}if(!choice.count)close_choice(choice.id);}}
 }
 else if(kind==HERO_UPGRADED){if(hero==53)h[H_USED]=0;else if(hero==59)h[H_RAVAGER_CHARGES]++;}
 else if(kind==HERO_TRIPLED&&hero==58)w.player[P_MINERAL_CAP]=fmaxf(0,w.player[P_MINERAL_CAP]-3);
}
}
