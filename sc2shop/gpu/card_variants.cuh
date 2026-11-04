#pragma once
#include "cards_champions.cuh"
#include "targets.cuh"
namespace tavern {
__device__ void Engine::menu_variant(int slot,int id,bool gold,int second){
 w.player[P_SELECTED_CARD]=0;Choice& choice=new_choice(C_CARD_VARIANT,slot);choice.role_template=id;
 for(int m=0;m<VARIANT_MENU_COUNT;m++)if(VARIANT_MENUS[m][0]==id&&VARIANT_MENUS[m][2]==second&&(second||VARIANT_MENUS[m][1]==gold)){
  for(int i=0;i<VARIANT_MENUS[m][3];i++){const int* r=VARIANT_ROWS[m][i];choice_option(choice,{r[0],r[1],r[2],r[3],r[4],r[5],r[6],r[7]});}break;
 }
}
__device__ void Engine::complete_variant(Choice& choice,const Option& option){
 int slot=choice.linked,id=choice.role_template,value=option.value;bool retired=!w.board[slot].present;
 if(retired)w.board[slot]=w.retired[slot];auto& c=w.board[slot];
 if(id==137){
  if(value==1&&w.player[P_MINERALS]>=1){minerals(w,-1);for(int s=1;s<=7;s++)if(s!=slot&&live(w.board[s])){uint16_t units[6];int n=0,limit=option.mode==O_DD?6:3;
   for(int i=0;i<w.board[s].unit_count&&n<limit;i++){int u=w.board[s].units[i];if(!(t.unit_flags[u]&((1<<6)|(1<<8))))units[n++]=u;}for(int i=0;i<n;i++)grant(slot,units[i],1);for(int i=0;i<n;i++)remove_unit(s,units[i]);
  }}else if(value==2&&(option.mode==O_DD||w.player[P_GAS]>=2))start_target({slot,T_MOBILIZE_MINER,option.mode==O_DD,0});
 }else{
  if(id==86||id==140||id==143||(id==146&&(!value||option.mode==O_D))){choice.role_index=0;c.role_count=1;c.roles[0]={id,0,{}};}
  int selection=id==86&&(c.flags&GOLD)?3:value;
  if(id==146){
   if(value)p(w,"gv_多次抉择变量")++;
   if(value){
    if(option.mode==O_D){auto& r=c.roles[choice.role_index];r.variant_count=1;r.variant[0]=value;}
    else{auto& last=c.roles[c.role_count-1];bool contains=false;for(int i=0;i<last.variant_count;i++)contains|=last.variant[i]==value;
     if(c.role_count&&last.template_id==146&&!contains&&last.variant_count<4)last.variant[last.variant_count++]=value;
     else c.roles[c.role_count++]={146,1,{value}};choice.role_index=c.role_count-1;
    }
    const int units[]={U_ArtanisVoid,U_VorazunChampion,U_FenixChampion,U_AlarakChampion};grant(slot,units[value-1],1);
    if(p(w,"gv_多次抉择变量")<2){menu_variant(slot,146,false,value);w.choices[w.last_choice_id].role_index=choice.role_index;}
   }else{auto& r=c.roles[choice.role_index];r.variant_count=4;for(int i=0;i<4;i++)r.variant[i]=i+1;}
  }else{
   c.roles[choice.role_index].variant_count=1;c.roles[choice.role_index].variant[0]=selection;
   if(id==86){const int races[]={0,2,3};c.race=races[selection-1];
    if(selection==2||selection==3){for(int u:{U_ZeratulVoidAiur01,U_FenixChampion,U_Pylon,U_VoidPylon})grant(slot,u,1);remove_unit(slot,U_RaynorCommando);}
    if(selection==1||selection==3){for(int u:{U_TychusChaingun,U_Swann,U_Stetmann,U_Reactor})grant(slot,u,1);remove_unit(slot,U_ArtanisVoid);}
   }else if(id==140){grant(slot,value==1?U_EliteBanshee:U_Spectre,4);remove_unit(slot,value==1?U_Tosh:U_Nova,-1);}
  }
 }
 if(retired){w.retired[slot]=w.board[slot];w.board[slot].present=0;}
}
__device__ void Engine::random_elites(unsigned mask,int count,int required){
 for(int i=0;i<count;i++){unsigned candidates=0;for(int s=1;s<=7;s++)if(mask&(1u<<s))for(int j=0;j<w.board[s].unit_count;j++){int u=w.board[s].units[j];if(t.elite[u]&&(!required||(t.unit_flags[u]&required))){candidates|=1u<<s;break;}}if(!candidates)break;random_elite(pick_slot(w,candidates),required);}
}
__device__ int Engine::first_council(int mode)const{
 for(int s=1;s<=7;s++)if(live(w.board[s]))for(int r=0;r<w.board[s].role_count;r++){const auto& role=w.board[s].roles[r];if(role.template_id==146)for(int j=0;j<role.variant_count;j++)if(role.variant[j]==mode)return s;}return 0;
}
__device__ void Engine::variants(int id,int slot,Event event){
 auto& c=w.board[slot];int k=event.kind,g=golden(c)?2:1;unsigned self=1u<<slot;Role role=*active_role;
 if(id==137){if(k==SELF_ENTER)menu_variant(slot,id,g==2);else if(k==SELF_SELL_PRE){w.mobilized_count=0;for(int i=0;i<event.card->unit_count;i++){int u=event.card->units[i];if(!(t.unit_flags[u]&(1<<8)))w.mobilized_units[w.mobilized_count++]=u;}p(w,"gv_战争动员单位数量记录")=w.mobilized_count;event.card->unit_count=0;start_target({slot,T_MOBILIZE_TRANSFER,0,0});}return;}
 if(!role.variant_count){if(k==SELF_ENTER){if(id==146)p(w,"gv_多次抉择变量")=0;menu_variant(slot,id,g==2);}return;}
 int mode=role.variant[0];
 switch(id){
 case 86:if(k==ROUND_END){if(mode==3)w.war_brothers[0]=w.war_brothers[1]=1;else{bool enough=__popc(slots(mode==1?2:0))>=3;w.war_brothers[0]=w.war_brothers[1]=0;for(int s=1;s<=7;s++)if(live(w.board[s])&&w.board[s].behavior==NORMAL)for(int j=0;j<w.board[s].role_count;j++){auto& r=w.board[s].roles[j];if(r.template_id==86&&r.variant_count&&r.variant[0]<=2)w.war_brothers[r.variant[0]-1]=enough;}}}break;
 case 140:
  if(k==RAPID_SELF)award(self,{1,{{mode==1?U_EliteBanshee:U_Spectre,2*g}}});
  else if(k==RAPID_ANY){if(mode==1)random_elites(slots(),2*g,1<<3);else{int start=randint(w,1,7),remaining=2*g;for(int j=0;j<7&&remaining;j++){int s=(start+j-1)%7+1;if(!w.board[s].present)continue;int n=min(remaining,unit_count(w.board[s],U_WarPig));for(int i=0;i<n;i++){grant(s,U_Spectre,1);remove_unit(s,U_WarPig);remaining--;}}}}
  else if(k==ROUND_END&&w.player[P_MINERALS]>=1){minerals(w,-1);change_addon(slot);}break;
 case 143:
  if(k==ROUND_END){if(mode==1){unsigned mask=slots(2)|slots(4);if(mask){int s=__ffs(mask)-1;float value=card_value(s);uint16_t units[200];int n=0;for(int i=0;i<w.board[s].unit_count;i++){int u=w.board[s].units[i];if(!(t.unit_flags[u]&(1<<8)))units[n++]=u;}int amount=min(int(value/(g==2?150:250)),n*g);for(int i=0;i<n;i++)remove_unit(s,units[i]);if(amount)spawn_callback({1,{{U_HunterKiller,amount}}},slot);}}
   else{award(self,{1,{{U_GiantYeti,g}}});unsigned targets=slots(1)|slots(4);random_elites(targets,__popc(targets)*2*g,1<<2);}
  }break;
 case 146:
  for(int j=0;j<role.variant_count;j++){int mode=role.variant[j];
   if(mode==1&&k==ROUND_END){int n=mass_count(slot,7);for(int i=0;i<n;i++)warp({2,{{U_ZealotAiur,2*g},{U_DragoonElite,2*g}}});mass_complete(slot,n);}
   else if(mode==2&&k==WARP_ANY&&first_council(2)==slot)award(self,{1,{{U_Oracle,1}}});
   else if(mode==3&&k==SELL_PRE&&event.card->race==2&&first_council(3)==slot){int targets[2],kinds[2],n=0;for(int i=0;i<2;i++){unsigned mask=warp_target();if(mask){targets[n]=__ffs(mask)-1;kinds[n++]=U_ZealotPurifier;}}finish_warp(targets,kinds,n,slot);random_elites(slots(),2);}
   else if(mode==4&&k==ROUND_END&&first_council(4)==slot)for(int s=1;s<=7;s++)if(slots(2)&(1u<<s)){if(c.unit_count>=200)break;int last=0;for(int i=0;i<w.board[s].unit_count;i++){int u=w.board[s].units[i];if(!(t.unit_flags[u]&((1<<6)|(1<<8))))last=u;}if(last&&economic(t,last)<=250){remove_unit(s,last);award(self,{1,{{U_HighTemplarTaldarim,1}}});}}
  }break;
 }
}
}
