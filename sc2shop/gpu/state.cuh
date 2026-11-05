#pragma once
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <stdint.h>
#include <initializer_list>
#include "generated_tables.h"

namespace tavern {

constexpr int TRAINING_ROUNDS = 16;
// Slots 1..15 keep their checkpoint offsets. Round 16 uses the previously unused slot 0.
__host__ __device__ constexpr int round_score_slot(int round) { return round % TRAINING_ROUNDS; }

enum TemplateColumn { PRESENT,TIER,RACE,IDENTITY,SUBTYPE,PACK,FLAGS,UNITS,UPGRADES,COPIES,TAGS };
enum CardFlag { GOLD=1,SALE_PROTECTED=2,EVOLVED3=4,PROJECTION=8,UNITS2=16 };
enum Behavior { NORMAL,MINER,EGG,INERT,QUEEN,INFECTED,FACTORY,OUTLAW };
enum EventKind {
 ENTER_PRE=1,ENTER_POST,SELF_ENTER,ROUND_START,ROUND_END,REFRESH_PRE,REFRESH_POST,
 TAVERN_UPGRADE,SELL_PRE,SELL_POST,MISSION_SELF,MISSION_ANY,MISSION_AFTER,
 SELF_UPGRADE,SELF_SELL_PRE,SELF_SELL_POST,DARK_SELF,DARK_ANY,SPAWN_SELF,SPAWN_ANY,
 HATCH_SELF,HATCH_ANY,WARP_SELF,WARP_ANY,ADDON_ANY,ADDON_SELF,RAPID_SELF,RAPID_ANY,
 GAIN_SHADOW_SELF,GAIN_SHADOW_ANY,LOSE_SHADOW_SELF,TAKEN_SELF,TAKEN_ANY,TRIPLE_ANY,
 PYLON_SELF,PYLON_ANY,VOID_PYLON_ANY,MASS_SELF,MASS_ANY
};
enum HeroEvent { HERO_INIT,HERO_ROUND_START,HERO_ROUND_END,HERO_ENTERED,HERO_SOLD,
 HERO_REFRESHED,HERO_UPGRADED,HERO_TRIPLED,HERO_PREPARE,HERO_START_INCOME,
 HERO_EXTRA_END,HERO_FOURTH_END,HERO_FOURTH_START,HERO_AFTER_CHOICE,HERO_EXTRA_UPGRADE };

struct Role { int template_id,variant_count,variant[4]; };
constexpr int CARD_UPGRADES=10; // Reachable maximum including multiple heroes.
struct Card {
 int present,template_id,tier,race,identity,subtype,instance_id,location,flags,behavior;
 int unit_count,upgrade_count,custom[26],artanis_guard,dark_container,war_pig_warps;
 uint16_t units[200];
 int upgrades[CARD_UPGRADES];
 int role_count;
 int display_template; // Retain the source name through infection/retirement.
 // Initial roles=1; fusion consumes two nongolden cards once. Council variant
 // callbacks reset the role list before their second selection. Four slots
 // cover the resulting compositions, independently of unit-list capacity.
 Role roles[4];
};

enum ChoicePurpose {
 C_NONE,C_REMOVE_UPGRADE,C_REMOVE_UPGRADE_GOLD,C_GREEDY,C_CARD_VARIANT,C_SCORCHED_EARTH,
 C_HERO_DISCOVER,C_HERO_RESERVE3,C_HERO_RESERVE5,C_HERO_CYCLONE,C_HERO_RAYNOR,
 C_HERO_VIKING,C_HERO_EVOLUTION,C_HERO_STARPORT,C_HERO_OVERSEER,C_HERO_HANSON,
 C_HERO_JUKEBOX_TIER,C_HERO_JUKEBOX_RACE,C_HERO_JUKEBOX_CARD,C_HERO_ORACLE,
 C_HERO_THOR,C_HERO_EXPLODE_ZONE,C_HERO_EXPLODE_SHOP,C_HERO_EXPLODE_RESERVE,
 C_HERO_MEDIVAC_LOAD,C_HERO_MEDIVAC_BUY,C_HERO_ADUN
};
enum OptionMode { O_NONE,O_D,O_DD,O_ONE,O_NEXT,O_EVOLUTION };
enum Footer { F_NONE,F_DECLINE_UPGRADE,F_EVOLUTION_REFRESH,F_HERO_CANCEL,F_MEDIVAC_DECLINE };
constexpr int CHOICE_ROWS=10; // Upgrade removal lists only the card's existing buffs.
struct Option { int kind,value,affected,boolean,accepts_mouse,mode,original,replacement; };
struct Choice {
 int id,round,linked,linked2,selected,count,return_unselected,footer,purpose,role_index,role_template;
 Option options[CHOICE_ROWS];
};
enum TargetKind {
 T_NONE,T_CHANGE_RACE,T_ADD_PYLONS,T_REMOVE_UPGRADE,T_SWAP_ON_SALE,T_SPREAD_SHADOW,
 T_NARUD,T_SHADOW_FUSION,T_MOBILIZE_MINER,T_MOBILIZE_TRANSFER,T_NAGITO_FIRST,T_NAGITO_SECOND,T_HATCHERY_SALE
};
struct Target { int origin,kind,gold;unsigned slots; };
struct Selection { int active,buttons[8],deploy_template,shop_slot; };
struct PendingReward { int kind,template_id,remaining,serial,origin; };

struct World {
 uint64_t seed,episode;
 curandStatePhilox4_32_10_t rng;
 int round,steps,done,phase,hero,pack_mask,rule_version;
 int next_shop_id,next_board_id;
 int shop[15],shop_ids[15],remaining[TEMPLATE_COUNT];
 float player[PLAYER_COUNT],positions[POSITION_COUNT];
 int hero_state[HERO_FIELDS];
 uint16_t hero_units[200];
 int hero_stock[500],hero_catalog[50][3],hero_offers[5];
 Card board[8],retired[8];
 int operations[4],previous_operations[4];
 float round_scores[TRAINING_ROUNDS],potential,last_public_score;
 int turn_steps,forced_turns;
 Choice choices[31]; // IDs 1..30; ID 0 is the source's unqueued temporary choice.
 int choice_order[30],choice_count,last_choice_id;
 int choice_memory_affected[31][CHOICE_ROWS],choice_memory_boolean[31][CHOICE_ROWS];
 Target target,target_queue[50];int target_count;
 Selection selection;
 PendingReward start_rewards[40],end_rewards[40];int start_count,end_count,greedy_serial;
 uint16_t temporary_units[2000],testing_units[200],mobilized_units[200];
 int temporary_count,testing_count,mobilized_count,highest_hatched;
 int upgrade_counts[101],pool_candidates[10],candidate_count,triple_draw_index;
 int conditional_discover_count,conditional_discover_templates[5],nagito_first;
 unsigned char narud_destroyed[TEMPLATE_COUNT],hero_purchased[TEMPLATE_COUNT];
 int war_brothers[2];
};

struct StaticTables {
 const int *templates;
 const uint16_t *template_units;
 const int *template_custom,*template_upgrades,*unit_flags;
 const float *unit_values,*player_defaults,*position_defaults;
 // Overrides are already resolved at the run/rule publication boundary.
 const int *pool_copies;
 const float *reward_values,*public_values;
 const int *elite,*morph,*upgrade_definitions;
 const float *terrazine;
 const uint64_t *subscriptions;
 const float *score_units,*buff_coefficients,*score_parameters;
 const uint64_t *combat_masks;
 const int *crowd_index,*crowd_ids,*compiled_buffs,*airdrop_overrides;
 const uint64_t *active_upgrades;
 const float *policy_descriptors;
 const uint64_t *buff_membership;
 const float *card_reward_factors;
};

__device__ __forceinline__ int field(const StaticTables& t,int id,int column){return t.templates[id*11+column];}
__device__ __forceinline__ float& p(World& w,const char* key){return w.player[player_key(key)];}
__device__ __forceinline__ float& pos(World& w,const char* key,int slot){return w.positions[position_key(key)+slot];}
__device__ __forceinline__ bool live(const Card& c){return c.present&&c.template_id!=0;}
__device__ __forceinline__ bool golden(const Card& c){return (c.flags&GOLD)&&c.identity!=8;}
__device__ __forceinline__ void minerals(World& w,int n){w.player[P_MINERALS]=fmaxf(0,w.player[P_MINERALS]+n);}
__device__ __forceinline__ void gas(World& w,int n){w.player[P_GAS]=fmaxf(0,fminf(w.player[P_GAS_CAP],w.player[P_GAS]+n));}
__device__ __forceinline__ void refreshes(World& w,int amount,bool temporary=true){
 float& total=w.player[P_FREE_REFRESH];float& limited=w.player[P_TEMP_REFRESH];
 if(amount>0){total+=amount;if(temporary)limited+=amount;}
 else if(amount<0){int cost=-amount;limited=fmaxf(0,limited-(temporary?cost:fmaxf(cost-(total-limited),0)));total=fmaxf(0,total-cost);}
}
// Rejection removes integer modulo bias. This is sampling mathematics, not a
// runtime state validator. All call sites pass a positive range.
__device__ __forceinline__ unsigned bounded(World& w,unsigned bound){
 unsigned value=curand(&w.rng),threshold=(-bound)%bound;
 while(value<threshold)value=curand(&w.rng);
 return value%bound;
}
__device__ __forceinline__ int randint(World& w,int first,int last){return first+bounded(w,last-first+1);}

__device__ void make_card(Card& c,const StaticTables& t,int id,int slot){
 c.present=1;c.template_id=id;c.display_template=id;c.tier=field(t,id,TIER);c.race=field(t,id,RACE);
 c.identity=field(t,id,IDENTITY);c.subtype=field(t,id,SUBTYPE);c.location=slot;c.instance_id=0;
 c.flags=field(t,id,FLAGS);c.behavior=NORMAL;c.unit_count=field(t,id,UNITS);c.upgrade_count=field(t,id,UPGRADES);
 c.artanis_guard=c.dark_container=c.war_pig_warps=0;
 c.role_count=1;c.roles[0]={id,0,{0,0,0,0}};
 for(int i=0;i<c.unit_count;i++)c.units[i]=t.template_units[id*200+i];
 for(int i=0;i<c.upgrade_count;i++)c.upgrades[i]=t.template_upgrades[id*10+i];
 for(int i=0;i<26;i++)c.custom[i]=slot?0:t.template_custom[id*26+i];
 if(slot){c.custom[23]=1;c.flags=(c.flags&(PROJECTION|UNITS2))|(c.identity==8?GOLD:0);}
}

__device__ __forceinline__ void set_good(World& w,int slot,int id){w.shop[slot]=id;w.shop_ids[slot]=++w.next_shop_id;if(w.hero==47&&slot>=1&&slot<=8)w.hero_state[H_ALDARIS_DISCOUNT1+slot-1]=0;}
__device__ void return_card(World& w,const StaticTables& t,int id){
 if(id<=0||t.pool_copies[id]<0)return;
 int tier=field(t,id,TIER),identity=field(t,id,IDENTITY);
 if(tier<=6&&identity!=2&&identity!=3&&identity!=4)w.remaining[id]++;
}
__device__ int draw(World& w,const StaticTables& t,int tier,unsigned races=15);
__device__ void clear_good(World& w,const StaticTables& t,int slot,bool give_back){
 int id=w.shop[slot];if(give_back)return_card(w,t,id);w.shop[slot]=w.shop_ids[slot]=0;
 if(slot>=1&&slot<=8){
  if(w.hero==47)w.hero_state[H_ALDARIS_DISCOUNT1+slot-1]=0;
 }
}
__device__ bool eligible(const StaticTables& t,int id,int tier,unsigned races){
 int level=field(t,id,TIER);
 return (races&(1u<<field(t,id,RACE)))&&(tier==0||(tier>0?level<=tier:level==-tier));
}
__device__ int draw(World& w,const StaticTables& t,int tier,unsigned races){
 int total=0;
 for(int id=1;id<TEMPLATE_COUNT;id++)if(eligible(t,id,tier,races))total+=w.remaining[id];
 if(!total)return 0;
 int pick=bounded(w,total);
 for(int id=1;id<TEMPLATE_COUNT;id++)if(eligible(t,id,tier,races)){
  int n=w.remaining[id];if(pick<n){w.remaining[id]--;return id;}pick-=n;
 }
 return 0;
}
__device__ void deal_shop(World& w,const StaticTables& t){
 if(w.player[P_BLOCK_DEAL])return;
 if(!w.player[P_FROZEN]){
  for(int slot=1;slot<=8;slot++)clear_good(w,t,slot,true);
  if(w.player[P_SELECTED_GOOD]<=8)w.player[P_SELECTED_GOOD]=0;
 }
 const int counts[7]={0,3,4,4,5,5,6};
 unsigned races=15;int excluded=w.hero_state[H_EXCLUDED_RACE];if(excluded)races&=~(1u<<(excluded-1));
 int tier=w.player[P_TIER];
 for(int slot=1;slot<=counts[tier];slot++)if(!w.shop[slot]){
  set_good(w,slot,draw(w,t,tier,races));
  if(w.hero==19&&w.shop[slot])w.hero_state[H_USED]=0;
 }
}

}
