#pragma once
#include "state.cuh"

namespace tavern {
struct Event {int kind,subject;Card* card;};
struct UnitAmount {int id,count;};
struct Batch {int count;UnitAmount units[8];};

struct Engine {
 World& w;const StaticTables& t;
 Role* active_role=nullptr;int active_role_index=0;
 World* round_end=nullptr;
 float* round_metrics=nullptr;const float* race_values=nullptr;
 float completed_reward=0;
 int episode_rounds=TRAINING_ROUNDS;
 __device__ __noinline__ unsigned slots(int race=-1)const;
 __device__ __noinline__ unsigned adjacent(int slot,int race=-1,bool left=true,bool right=true)const;
 __device__ __noinline__ bool has_role(const Card& c,int id)const;
 __device__ __noinline__ int aura(int id)const;
 __device__ __noinline__ bool psionic(const Card& c)const;
 __device__ __noinline__ bool psionic_active(int slot)const;
 __device__ __noinline__ int powered(int slot)const;
 __device__ __noinline__ int mass_count(int slot,int threshold)const;
 __device__ __noinline__ void mass_complete(int slot,int count);
 __device__ __noinline__ void clear_aux();
 __device__ __noinline__ void emit(Event event,unsigned mask=254);
 __device__ __noinline__ void dispatch(int template_id,int slot,Event event);
 __device__ __noinline__ int grant(int slot,int unit,int count);
 __device__ __noinline__ void award(unsigned mask,Batch units);
 __device__ __noinline__ void sacrifice(int slot);
 __device__ __noinline__ bool upgrade_eligible(const Card& card,int upgrade)const;
 __device__ __noinline__ bool add_upgrade(int slot,int upgrade,bool trigger=true);
 __device__ __noinline__ int remove_unit(int slot,int kind,int count=1);
 __device__ __noinline__ int change_units(int slot,int original,int replacement,int count=1);
 __device__ __noinline__ int change_family(int slot,int original,int replacement,int count=-1);
 __device__ __noinline__ void elite(unsigned mask,int kind,int count);
 __device__ __noinline__ void exchange(int slot,int original,int replacement,int ratio);
 __device__ __noinline__ void fix_addons(int slot);
 __device__ __noinline__ void addon_counts(int counts[8][3]);
 __device__ __noinline__ int labs()const;
 __device__ __noinline__ void change_addon(int slot,int replacement=0,bool force=false);
 __device__ __noinline__ void rapid(int slot);
 __device__ __noinline__ void round_production(int slot);
 __device__ __noinline__ void mission(int slot,int index,int threshold);
 __device__ __noinline__ bool dark_container(const Card& card)const;
 __device__ __noinline__ void gain_dark(int slot,int count);
 __device__ __noinline__ void lost_card(int slot,const Card& card);
 __device__ __noinline__ void remove_card(int slot,bool give_back=true,bool notify=true);
 __device__ __noinline__ unsigned ensure_egg();
 __device__ __noinline__ void spawn(Batch units,int origin=0);
 __device__ __noinline__ void spawn_callback(Batch units,int origin,bool left_only=false);
 __device__ __noinline__ void hatch(int origin,Batch units);
 __device__ __noinline__ void hatch_bulk(int origin,int kind,int count,bool extra_zagara=false,bool extra_positive=false);
 __device__ __noinline__ void hatch_same(int slot,int kind,int count);
 __device__ __noinline__ void hatch_egg(int slot);
 __device__ __noinline__ unsigned warp_target();
 __device__ __noinline__ void warp(Batch units,int repetitions=1);
 __device__ __noinline__ void project(int slot);
 __device__ __noinline__ void gain_shadow(int slot);
 __device__ __noinline__ void projection_round(int slot);
 __device__ __noinline__ void take_cards(int receiver,unsigned targets,bool inherit=true,bool notify=true);
 __device__ __noinline__ void take_ordered(int receiver,const int* targets,int count,bool inherit=true,bool notify=true);
 __device__ __noinline__ void discover_tier(int tier);
 __device__ __noinline__ void receive_card(int template_id);
 __device__ __noinline__ void enter_card(int template_id,int slot);
 __device__ __noinline__ bool triple_possible(int template_id)const;
 __device__ __noinline__ void triple(int template_id);
 __device__ __noinline__ bool begin_deployment(int template_id,int shop_slot=-1);
 __device__ __noinline__ void deploy(Selection selection,int slot);
 __device__ __noinline__ void auxiliary(int template_id,int slot);
 __device__ __noinline__ void choose_card(int index);
 __device__ __noinline__ void hunter_discover(bool gold=false);
 __device__ __noinline__ void sell(int slot);
 __device__ __noinline__ void hero_choose(Choice& choice,const Option& option);
 __device__ __noinline__ void hero_activate();
 __device__ __noinline__ void hero_select(int slot);
 __device__ __noinline__ void hero_bought(bool triple,int template_id,bool discount,int shop_slot);
 __device__ __noinline__ void core_purchase(int template_id,int shop_slot);
 __device__ __noinline__ int purchase_price(int template_id,bool triple=false,int shop_slot=0)const;
 __device__ __noinline__ void hero_upgrade_options(Choice& choice,int slot);
 __device__ __noinline__ bool hero_available()const;
 __device__ __noinline__ unsigned hero_targets()const;
 __device__ __noinline__ void evolution_menu(int replacing=0);
 __device__ __noinline__ void hero_discover(int tier,int purpose=C_HERO_DISCOVER,bool zerg=false,bool fourth=true);
 __device__ __noinline__ void hanson_menu();
 __device__ __noinline__ void jukebox_page(int tier,int race,int offset=0);
 __device__ __noinline__ void colossus_receive(int id);
 __device__ __noinline__ void upgrade_discover(int slot,int first,int last);
 __device__ __noinline__ int evolution_target(int unit,const Option& option)const;
 __device__ __noinline__ void starport(bool start);
 __device__ __noinline__ void apply(int action);
 __device__ __noinline__ void legal(bool* output)const;
 __device__ __noinline__ float score(float* parts=nullptr)const;
 __device__ __noinline__ float reward_score(const float* parts=nullptr)const;
 __device__ __noinline__ void measure_round(float* out)const;
 __device__ __noinline__ void start_rewards();
 __device__ __noinline__ void end_rewards();
 __device__ __noinline__ Choice& new_choice(int purpose=C_NONE,int linked=0,int footer=F_NONE);
 __device__ __noinline__ void close_choice(int id);
 __device__ __noinline__ void choice_option(Choice& choice,Option option);
 __device__ __noinline__ void prepare_discover(int race=-1,int minimum=-1,int maximum=-1,int subtype=0,int tag=0,int excluded=0,bool repeats=false);
 __device__ __noinline__ int take_discover(int one_based);
 __device__ __noinline__ bool start_target(Target target);
 __device__ __noinline__ bool target_eligible(const Target& target,int slot)const;
 __device__ __noinline__ void finish_target(int slot=0);
 __device__ __noinline__ void combine(int source,int target);
 __device__ __noinline__ void menu_variant(int slot,int template_id,bool gold=false,int second=0);
 __device__ __noinline__ void complete_variant(Choice& choice,const Option& option);
 __device__ __noinline__ void variants(int id,int slot,Event event);
 __device__ __noinline__ void random_elites(unsigned mask,int count,int required=0);
 __device__ __noinline__ int first_council(int mode)const;
 __device__ __noinline__ void hero_event(int kind,int slot=0,Card* card=nullptr);
 __device__ __noinline__ void hero6_event(int kind,int slot=0,Card* card=nullptr);
 __device__ __noinline__ bool hero6_available()const;
 __device__ __noinline__ unsigned hero6_targets()const;
 __device__ __noinline__ void hero6_activate();
 __device__ __noinline__ void hero6_select(int slot);
 __device__ __noinline__ void hero6_choose(Choice& choice,const Option& option);
 __device__ __noinline__ void hero6_thor(int slot,int start=0);
 __device__ __noinline__ void hero6_adun();
 __device__ __noinline__ bool hero6_adun_usable(int index)const;
 __device__ __noinline__ void hero6_adun_refresh(int index);
 __device__ __noinline__ void outlaw_event(int slot,Event event);
 __device__ __noinline__ bool thor_option(int slot,int id)const;
 __device__ __noinline__ void custom_event(int slot,Event event);
 __device__ __noinline__ void terran(int id,int slot,Event event);
 __device__ __noinline__ void basic(int id,int slot,Event event);
 __device__ __noinline__ void zerg(int id,int slot,Event event);
 __device__ __noinline__ void protoss(int id,int slot,Event event);
 __device__ __noinline__ void dark(int id,int slot,Event event);
 __device__ __noinline__ void primal(int id,int slot,Event event);
 __device__ __noinline__ void special(int id,int slot,Event event);
 __device__ __noinline__ void champions(int id,int slot,Event event);
 __device__ __noinline__ float card_value(int slot)const;
 __device__ __noinline__ void manufacture(int slot,int price,int product,int amount);
 __device__ __noinline__ void finish_warp(const int* targets,const int* kinds,int count,int origin);
 __device__ __noinline__ void random_elite(int slot,int required=0,int excluded=0);
};

__device__ unsigned Engine::slots(int race)const{
 unsigned mask=0;for(int i=1;i<=7;i++)if(live(w.board[i])&&(race<0||w.board[i].race==race))mask|=1u<<i;return mask;
}
__device__ unsigned Engine::adjacent(int slot,int race,bool left,bool right)const{
 unsigned mask=slots(race);return mask&((left&&slot>1?1u<<(slot-1):0)|(right&&slot<7?1u<<(slot+1):0));
}
__device__ bool Engine::has_role(const Card& c,int id)const{
 if(c.behavior!=NORMAL)return false;for(int i=0;i<c.role_count;i++)if(c.roles[i].template_id==id)return true;return false;
}
__device__ int Engine::aura(int id)const{
 int first=0;for(int i=1;i<=7;i++)if(live(w.board[i])){
  auto& c=w.board[i];if(c.behavior==NORMAL&&(has_role(c,id)||(id==64&&c.artanis_guard))){if(golden(c))return i;if(!first)first=i;}
 }return first;
}
__device__ bool Engine::psionic(const Card& c)const{
 if(c.behavior==QUEEN)return true;
 const int ids[]={7,14,29,38,48,56,69,74,76,77,135};
 for(int id:ids)if(has_role(c,id))return true;return false;
}
__device__ bool Engine::psionic_active(int slot)const{
 for(int i=1;i<=7;i++)if(live(w.board[i])&&w.board[i].tier>w.board[slot].tier&&psionic(w.board[i]))return true;return false;
}
__device__ int Engine::powered(int slot)const{
 int source=aura(126),factor=source?(golden(w.board[source])?3:2):1,total=0;
 for(int i=1;i<=7;i++)if(live(w.board[i])&&abs(i-slot)<=p(w,"gv_能量场范围")){
  auto& c=w.board[i];for(int j=0;j<c.unit_count;j++)total+=c.units[j]==U_Pylon?1:c.units[j]==U_VoidPylon?factor:0;
 }return total;
}
__device__ int Engine::mass_count(int slot,int threshold)const{int value=powered(slot);return value<threshold?0:min(2,value/threshold)+bool(aura(64));}
__device__ void Engine::mass_complete(int slot,int count){
 if(count){for(int i=0;i<count;i++)emit({MASS_SELF,slot,nullptr},1u<<slot);emit({MASS_ANY,slot,nullptr});}
}
__device__ void Engine::clear_aux(){
 for(int i=1;i<=7;i++)if(live(w.board[i])){pos(w,"gv_StopAnyPylonEffect",i)=0;pos(w,"gv_StopVoidPylonEffect",i)=0;}
}
__device__ bool Engine::dark_container(const Card& c)const{
 if(c.behavior!=NORMAL)return false;if(c.dark_container)return true;for(int id=95;id<=100;id++)if(has_role(c,id))return true;return false;
}
__device__ bool same_units(const StaticTables& t,int a,int b){return a==b||t.morph[a]==b;}
__device__ int unit_count(const Card& c,int id){int n=0;for(int i=0;i<c.unit_count;i++)n+=c.units[i]==id;return n;}
__device__ bool is_reactor_addon(int id){return id==U_Reactor||id==U_TechReactor;}
__device__ bool is_tech_lab_addon(int id){return id==U_TechLab||id==U_TechReactor;}
__device__ int reactor_addons(const Card& c){int n=0;for(int i=0;i<c.unit_count;i++)n+=is_reactor_addon(c.units[i]);return n;}
__device__ unsigned addon_kinds(const Card& c){
 unsigned kinds=0;
 for(int i=0;i<c.unit_count&&kinds!=3;i++){
  const int id=c.units[i];
  kinds|=unsigned(is_reactor_addon(id))|(unsigned(is_tech_lab_addon(id))<<1);
 }
 return kinds;
}
__device__ bool has_upgrade(const Card& c,int id){for(int i=0;i<c.upgrade_count;i++)if(c.upgrades[i]==id)return true;return false;}
__device__ float economic(const StaticTables& t,int id){return t.unit_values[id*4];}
}
