#pragma once
#include "engine.cuh"
namespace tavern {
__device__ Choice& Engine::new_choice(int purpose,int linked,int footer){
 unsigned occupied=1;
 for(int i=0;i<w.choice_count;i++)occupied|=1u<<w.choice_order[i];
 int id=__ffs(~occupied&0x7ffffffe)-1;
 if(id<0)id=0;
 w.last_choice_id=id;
 Choice& c=w.choices[id];
 c.id=id;c.round=w.round;c.linked=linked;c.linked2=c.selected=c.count=0;
 c.return_unselected=1;c.footer=footer;c.purpose=purpose;
 c.role_index=active_role_index;c.role_template=0;
 if(id)w.choice_order[w.choice_count++]=id;
 return c;
}
__device__ void Engine::choice_option(Choice& c,Option option){
 int i=c.count;
 if(c.purpose<C_HERO_THOR){
  if(option.kind==0||option.kind==2)option.affected=w.choice_memory_affected[c.id][i];
  if(option.kind==0||option.kind==1)option.boolean=w.choice_memory_boolean[c.id][i];
 }
 c.options[c.count++]=option;
}
__device__ void Engine::close_choice(int id){
 Choice& c=w.choices[id];
 for(int i=0;i<c.count;i++){
  const Option& o=c.options[i];
  if(c.return_unselected&&(o.kind==2||(o.kind==1&&i+1!=c.selected)))return_card(w,t,o.value);
  w.choice_memory_affected[id][i]=o.affected;w.choice_memory_boolean[id][i]=o.boolean;
 }
 int next=0;for(int i=0;i<w.choice_count;i++)if(w.choice_order[i]!=id)w.choice_order[next++]=w.choice_order[i];
 w.choice_count=next;
}
__device__ void Engine::prepare_discover(int race,int minimum,int maximum,int subtype,int tag,int excluded,bool repeats){
 // Count-weighted sampling replaces the legacy full-pool biased shuffle.
 // Candidate preparation does not consume pool copies; take_discover does.
 int weights[TEMPLATE_COUNT],total=0;
 for(int id=0;id<TEMPLATE_COUNT;id++){
  int tier=field(t,id,TIER);
  bool included=id!=excluded&&field(t,id,IDENTITY)!=2&&field(t,id,IDENTITY)!=4&&(race<0||race==field(t,id,RACE))&&
   (minimum<0||minimum<=tier)&&(maximum<0||maximum>=tier)&&
   (!subtype||subtype==field(t,id,SUBTYPE))&&(!tag||(field(t,id,TAGS)&(1<<tag)));
  weights[id]=included?w.remaining[id]:0;total+=weights[id];
 }
 w.candidate_count=0;
 for(int i=0;i<10&&total;i++){
  int ticket=bounded(w,total),id=0;
  while(ticket>=weights[id])ticket-=weights[id++];
  w.pool_candidates[w.candidate_count++]=id;
  if(repeats){weights[id]--;total--;}else{total-=weights[id];weights[id]=0;}
 }
}
__device__ int Engine::take_discover(int one_based){
 if(one_based>w.candidate_count)return 0;
 int id=w.pool_candidates[one_based-1];
 if(!w.remaining[id])return 0;
 w.remaining[id]--;return id;
}
__device__ void Engine::discover_tier(int tier){
 w.player[P_SELECTED_CARD]=0;Choice& c=new_choice();
 for(int i=0;i<3;i++){
  if(w.triple_draw_index==3){w.triple_draw_index=0;prepare_discover(-1,tier,tier);}
  int id=take_discover(++w.triple_draw_index);
  if(id)choice_option(c,{1,id,1,0,1,O_NONE,0,0});
 }
}
}
