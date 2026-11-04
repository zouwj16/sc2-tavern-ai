#pragma once
#include "deployment.cuh"
namespace tavern {
__device__ void Engine::hero_discover(int tier,int purpose,bool zerg,bool fourth){
 Choice& c=new_choice(purpose);bool delayed=purpose==C_HERO_RESERVE3||purpose==C_HERO_RESERVE5;c.return_unselected=zerg||delayed;
 if(zerg){for(int i=0;i<4;i++){int id=draw(w,t,tier,2);if(id)choice_option(c,{1,id,1,0,1,0,0,0});}}
 else{prepare_discover(-1,tier,tier);for(int i=1;i<=3;i++){int id=take_discover(i);if(id)choice_option(c,{delayed?2:1,id,1,0,1,0,0,0});}if(!delayed&&fourth)take_discover(4);}
 if(!c.count)close_choice(c.id);
}
__device__ void Engine::colossus_receive(int id){
 bool full=true;for(int s=9;s<15;s++)full&=bool(w.shop[s]);
 if(w.selection.active&&full&&__popc(slots())<7&&!triple_possible(id)&&(targeted(id)||field(t,id,IDENTITY)==3)){w.player[P_SELECTED_CARD]=0;p(w,"gv_定点部署id核实")=0;return;}receive_card(id);
}
__device__ void Engine::upgrade_discover(int slot,int first,int last){
 int candidates[40],n=last-first+1;for(int i=0;i<n;i++)candidates[i]=first+i;
 p(w,"gv_要添加效果的目标卡牌索引")=slot;Choice& choice=new_choice(C_NONE,w.board[slot].instance_id);choice.return_unselected=0;
 for(int i=0;i<3;i++){int pick=bounded(w,n),value=candidates[pick];for(int j=pick+1;j<n;j++)candidates[j-1]=candidates[j];n--;choice_option(choice,{4,value,w.board[slot].instance_id,0,1,0,0,0});}
}
__device__ int weighted_unit(World& w,const int (*rows)[2],int total){int ticket=bounded(w,total);for(int i=0;;i++){if(ticket<rows[i][1])return rows[i][0];ticket-=rows[i][1];}}
__device__ void Engine::evolution_menu(int replacing){
 Choice& choice=new_choice(C_HERO_EVOLUTION,0,F_EVOLUTION_REFRESH);choice.return_unselected=0;
 for(int i=0;i<5;i++){int roll=randint(w,1,max(1,100-5*w.hero_state[H_EVOLUTION_REFRESHES])),count,original,replacement;
  original=weighted_unit(w,EVOLUTION_NORMAL,EVOLUTION_NORMAL_WEIGHT);
  if(roll<=20){count=roll<=5?1:randint(w,2,3);replacement=roll<=5?weighted_unit(w,EVOLUTION_BIG,EVOLUTION_BIG_WEIGHT):weighted_unit(w,EVOLUTION_MEDIUM,EVOLUTION_MEDIUM_WEIGHT);}
  else{count=randint(w,3,5);do{replacement=weighted_unit(w,EVOLUTION_NORMAL,EVOLUTION_NORMAL_WEIGHT);}while(replacement==original);}
  choice_option(choice,{0,count,0,0,1,O_EVOLUTION,original,replacement});
 }
 if(replacing){close_choice(replacing);if(choice.id){for(int i=w.choice_count-1;i>0;i--)w.choice_order[i]=w.choice_order[i-1];w.choice_order[0]=choice.id;}}
}
__device__ int Engine::evolution_target(int unit,const Option& option)const{
 bool elite=unit==t.elite[option.original]&&option.replacement!=t.elite[option.original];
 if(same_units(t,unit,option.original)||elite||unit==U_Larva)return elite&&t.elite[option.replacement]?t.elite[option.replacement]:option.replacement;return 0;
}
__device__ void Engine::hanson_menu(){
 int* h=w.hero_state;if(!h[H_HANSON_PENDING])return;
 for(int i=0;i<w.choice_count;i++)if(w.choices[w.choice_order[i]].purpose==C_HERO_HANSON)return;
 bool any=false;for(int i=0;i<5;i++)any|=!h[H_HANSON_RESEARCH1+i];if(!any){h[H_HANSON_PENDING]=0;return;}
 Choice& choice=new_choice(C_HERO_HANSON);choice.return_unselected=0;for(int i=0;i<5;i++)if(!h[H_HANSON_RESEARCH1+i])choice_option(choice,{0,i+1,0,0,1,0,0,0});
}
__device__ void Engine::jukebox_page(int tier,int race,int offset){
 int cards[150],count=0;for(int id=1;id<=150;id++)if(field(t,id,PRESENT)&&field(t,id,TIER)==tier&&field(t,id,RACE)==race&&field(t,id,IDENTITY)!=2&&field(t,id,IDENTITY)!=4&&t.pool_copies[id]>=0)cards[count++]=id;
 int end=count-offset>4?offset+3:count;Choice& choice=new_choice(C_HERO_JUKEBOX_CARD,tier);choice.return_unselected=0;choice.linked2=race;
 for(int i=offset;i<end;i++)choice_option(choice,{2,cards[i],0,0,1,0,0,0});if(end<count)choice_option(choice,{0,end,0,0,1,O_NEXT,0,0});
}
__device__ void Engine::hero_choose(Choice& choice,const Option& option){
 if(choice.purpose>=C_HERO_THOR){hero6_choose(choice,option);return;}
 int* h=w.hero_state;int value=option.value;
 switch(choice.purpose){
 case C_HERO_CYCLONE:h[H_EXCLUDED_RACE]=value+1;break;
 case C_HERO_RESERVE3:h[H_RESERVED3]=value;break;case C_HERO_RESERVE5:h[H_RESERVED5]=value;break;
 case C_HERO_RAYNOR:if(value==1)add_upgrade(choice.linked,6);else{int id=w.board[choice.linked].template_id;if(id>0)for(int j=0;j<field(t,id,UNITS);j++){int u=t.template_units[id*200+j];if(!(t.unit_flags[u]&(1<<8)))grant(choice.linked,u,1);}}break;
 case C_HERO_VIKING:{auto& c=w.board[choice.linked];if(value==1)c.tier=min(7,c.tier+1);else if(value==2)c.tier=max(1,c.tier-1);else{hero_discover(max(1,c.tier-1),C_HERO_DISCOVER,false,false);remove_card(choice.linked);}h[H_USED]=1;break;}
 case C_HERO_EVOLUTION:
  for(int s=1;s<=7;s++)if(w.board[s].present){uint16_t before[200];int n=w.board[s].unit_count,count=0;for(int i=0;i<n;i++)before[i]=w.board[s].units[i];for(int i=0;i<n&&count<value;i++){int target=evolution_target(before[i],option);if(target)count+=change_units(s,before[i],target);}}break;
 case C_HERO_STARPORT:h[H_STARPORT_MODE]=value;h[H_USED]=1;break;
 case C_HERO_OVERSEER:prepare_discover(value,3,3,0,0,0,true);for(int i=0;i<2;i++){int id=take_discover(1);if(id)colossus_receive(id);}break;
 case C_HERO_JUKEBOX_TIER:{Choice& next=new_choice(C_HERO_JUKEBOX_RACE,value);next.return_unselected=0;for(int race=0;race<4;race++){bool any=false;for(int id=1;id<=150;id++)any|=field(t,id,PRESENT)&&field(t,id,TIER)==value&&field(t,id,RACE)==race&&field(t,id,IDENTITY)!=2&&field(t,id,IDENTITY)!=4&&t.pool_copies[id]>=0;choice_option(next,{0,race,0,0,any,0,0,0});}break;}
 case C_HERO_JUKEBOX_RACE:jukebox_page(choice.linked,value);break;
 case C_HERO_JUKEBOX_CARD:
  if(option.mode==O_NEXT)jukebox_page(choice.linked,choice.linked2,value);
  else{int count=++h[H_JUKEBOX_PICKS];h[count==1?H_JUKEBOX_PICK1:H_JUKEBOX_PICK2]=value;h[count==1?H_JUKEBOX_PICK_ROUND1:H_JUKEBOX_PICK_ROUND2]=w.round;receive_card(value);}break;
 case C_HERO_HANSON:
  h[H_HANSON_RESEARCH1+value-1]=1;h[H_HANSON_PENDING]--;if(value==1)h[H_HANSON_REWARD]=1;
  else if(value==3){unsigned mask=0;bool zerg=true;for(int s=1;s<=7;s++)if(live(w.board[s])&&w.board[s].upgrade_count<w.player[P_UPGRADE_CAP]){mask|=1u<<s;zerg&=w.board[s].race==1;}for(int s=1;s<=7;s++)if(mask&(1u<<s))add_upgrade(s,10);if(mask&&zerg){h[H_HANSON_ZERG]=1;for(int i=0;i<5;i++)h[H_HANSON_RESEARCH1+i]=0;h[H_HANSON_PENDING]=h[H_HANSON_REWARD]=0;}}break;
 case C_HERO_ORACLE:if(option.kind==0){Choice& next=new_choice(C_HERO_ORACLE,choice.linked,F_HERO_CANCEL);next.return_unselected=0;for(int u:{5,7,9})choice_option(next,{4,u,choice.linked,0,1,0,0,0});}break;
 }
}
}
