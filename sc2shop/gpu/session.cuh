#pragma once
#include "scoring.cuh"
#include <cuda_fp16.h>
namespace tavern {
constexpr int ACTIONS=65, OBS_TEMPLATES=31, OBS_UNITS=1400;
// Reserved observation-only ID. Keep this out of the generated World schema.
constexpr int ARTANIS_GUARD_ROLE_ID=300;
constexpr int OBS_FLOATS=16+PLAYER_COUNT+POSITION_COUNT+HERO_FIELDS+28+7*95+80;
struct TrainingRules {
 const float* weights; float scale,floor[TRAINING_ROUNDS],floor_coefficient;
 int turn_limit,freeze_end,shaping; uint64_t hero_mask;
 const unsigned char* banned_card_sales; int science_vessel_skill_min_round;
 int episode_rounds;
};
__device__ int next_hero(World& w,const TrainingRules& rules){
 uint64_t mask=rules.hero_mask;
 static_assert(HERO_COUNT<=64,"Hero selection mask supports at most 64 heroes");
 if(mask==(~0ULL>>(64-HERO_COUNT)))return 1+bounded(w,HERO_COUNT);
 int index=bounded(w,__popcll(mask));
 while(index--)mask&=mask-1;
 return __ffsll(mask);
}
__device__ bool pending(const World& w){return w.hero_state[H_STAGE]||w.selection.active||w.target.kind||w.choice_count;}
__device__ bool science_vessel_skill_delayed(const World& w,const TrainingRules& rules){
 return w.hero==SCIENCE_VESSEL_HERO&&w.round<rules.science_vessel_skill_min_round;
}
__device__ bool oracle_skill_cancel(const World& w){
 if(!w.choice_count||w.hero_state[H_STAGE]||w.selection.active||w.target.kind)return false;
 const auto& choice=w.choices[w.choice_order[0]];
 return choice.purpose==C_HERO_ORACLE&&choice.footer==F_HERO_CANCEL;
}
__device__ void training_mask(const Engine& e,bool* mask,const TrainingRules& rules){
 e.legal(mask);const auto& w=e.w;
 if(mask[CHOICE_FOOTER_ACTION]&&oracle_skill_cancel(w))mask[CHOICE_FOOTER_ACTION]=false;
 if(w.done||pending(w))return;
 if((rules.turn_limit&&w.turn_steps>=rules.turn_limit)||(rules.freeze_end&&w.player[P_FROZEN])){
  for(int a=0;a<ACTIONS;a++)mask[a]=a==0;return;
 }
 if(rules.freeze_end){bool goods=false;for(int s=1;s<=8;s++)goods|=w.shop[s]!=0;if(w.round==rules.episode_rounds||!goods)mask[3]=false;}
 if(science_vessel_skill_delayed(w,rules))mask[HERO_SKILL_ACTION]=false;
 if(rules.banned_card_sales){
  for(int s=1;s<=7;s++){int id=w.board[s].template_id;if(w.board[s].present&&id>0&&id<TEMPLATE_COUNT&&rules.banned_card_sales[id])mask[19+s]=false;}
  for(int s=9;s<=14;s++){int id=w.shop[s];if(id>0&&id<TEMPLATE_COUNT&&rules.banned_card_sales[id])mask[38+s]=false;}
 }
}
__device__ float remaining_weight(const World& w,const TrainingRules& rules){float value=0;if(!w.done)for(int r=w.round;r<=TRAINING_ROUNDS;r++)value+=rules.weights[r-1];return value;}
__device__ void initialize_episode(World& w,const StaticTables& t,uint64_t seed,uint64_t episode,int hero,int packs,int version){
 w.seed=seed;w.episode=episode;curand_init(seed,episode,0,&w.rng);
 w.round=1;w.steps=w.done=w.phase=w.next_shop_id=w.next_board_id=0;
 w.hero=hero;w.pack_mask=packs;w.rule_version=version;w.potential=0;w.turn_steps=w.forced_turns=0;
 w.choice_count=w.last_choice_id=w.target_count=w.start_count=w.end_count=w.greedy_serial=0;
 w.temporary_count=w.testing_count=w.mobilized_count=w.highest_hatched=0;
 w.candidate_count=w.conditional_discover_count=w.nagito_first=0;w.triple_draw_index=3;
 w.target={};w.selection={};w.war_brothers[0]=w.war_brothers[1]=0;
 for(int i=0;i<PLAYER_COUNT;i++)w.player[i]=t.player_defaults[i];
 for(int i=0;i<POSITION_COUNT;i++)w.positions[i]=t.position_defaults[i];
 for(int i=0;i<HERO_FIELDS;i++)w.hero_state[i]=0;
 for(int i=0;i<15;i++)w.shop[i]=w.shop_ids[i]=0;
 for(int i=0;i<8;i++){w.board[i].present=w.board[i].template_id=0;w.retired[i].present=w.retired[i].template_id=0;}
 for(int i=0;i<4;i++)w.operations[i]=w.previous_operations[i]=0;
 for(int i=0;i<TRAINING_ROUNDS;i++)w.round_scores[i]=0;
 for(int id=0;id<TEMPLATE_COUNT;id++){w.remaining[id]=(packs&(1<<field(t,id,PACK)))?max(0,t.pool_copies[id]):0;w.narud_destroyed[id]=w.hero_purchased[id]=0;}
 for(int i=0;i<101;i++)w.upgrade_counts[i]=0;
 for(int id=0;id<31;id++)for(int r=0;r<CHOICE_ROWS;r++)w.choice_memory_affected[id][r]=w.choice_memory_boolean[id][r]=0;
 for(int i=0;i<5;i++)w.conditional_discover_templates[i]=0;
 deal_shop(w,t);Engine{w,t}.hero_event(HERO_INIT);
}
// The observation is written directly into rollout storage on the current CUDA
// stream. Ordered unit IDs stay on device; no Python state or token sorting.
__device__ int observed_role_id(const Card& card,int role){
 if(role<card.role_count)return card.roles[role].template_id;
 return card.artanis_guard&&role==card.role_count?ARTANIS_GUARD_ROLE_ID:0;
}
__device__ float raw_feature(const World& w,int index){
 if(index<16){switch(index){
  case 0:return w.round;case 1:return w.hero;case 2:return w.turn_steps;case 3:return w.choice_count;
  case 4:return w.selection.active;case 5:return w.target.kind;case 6:return w.target.origin;case 7:return w.target.slots;
  case 8:return w.selection.deploy_template;case 9:return w.selection.shop_slot;case 10:return w.start_count;case 11:return w.end_count;
  case 12:return w.temporary_count;case 13:return w.highest_hatched;case 14:return w.pack_mask;default:return w.done;
 }}index-=16;
 if(index<PLAYER_COUNT)return w.player[index];index-=PLAYER_COUNT;
 if(index<POSITION_COUNT)return w.positions[index];index-=POSITION_COUNT;
 if(index<HERO_FIELDS)return w.hero_state[index];index-=HERO_FIELDS;
 if(index<28){if(index<4)return w.operations[index];if(index<8)return w.previous_operations[index-4];if(index<15)return w.selection.buttons[index-7];return 0;}index-=28;
 if(index<7*95){const Card& c=w.board[index/95+1];int j=index%95;if(!c.present)return 0;
  if(j<8){switch(j){case 0:return c.present;case 1:return c.tier;case 2:return c.race;case 3:return c.identity;case 4:return c.subtype;case 5:return c.flags;case 6:return c.behavior;default:return c.unit_count;}}
  j-=8;if(j<26)return c.custom[j];j-=26;
  if(j<41){int count=0;for(int i=0;i<c.upgrade_count;i++)count+=c.upgrades[i]==j;return count;}j-=41;
  int role=j/5,column=j%5;
  if(!column)return observed_role_id(c,role);
  return role<c.role_count?c.roles[role].variant[column-1]:0;
 }index-=7*95;
 if(!w.choice_count)return 0;const Choice& c=w.choices[w.choice_order[0]];int row=index/8;if(row>=c.count)return 0;const Option& o=c.options[row];
 switch(index%8){case 0:return o.kind;case 1:return o.value;case 2:return o.affected;case 3:return o.boolean;case 4:return o.accepts_mouse;case 5:return o.mode;case 6:return o.original;default:return o.replacement;}
}
constexpr int OBS_GLOBAL=OBS_FLOATS-7*95-80, OBS_RICH=64;
__device__ float rich_feature(const World& w,const StaticTables& t,int i){
 if(i<12)return (w.pack_mask>>(i+1))&1;
 if(i==12)return w.phase;
 if(i>=13&&i<21){if(!w.choice_count)return 0;const Choice& c=w.choices[w.choice_order[0]];
  switch(i){case 13:return c.purpose;case 14:return c.linked;case 15:return c.linked2;case 16:return c.role_template;
   case 17:return c.role_index;case 18:return c.footer;case 19:return c.return_unselected;default:return c.selected;}}
 if(i<28){const Card& c=w.board[i-20];float value=0;if(c.present)for(int j=0;j<c.unit_count;j++)value+=economic(t,c.units[j]);return value;}
 if(i<44){int slot=(i-28)%8+1,id=w.shop[slot];return id?Engine{const_cast<World&>(w),t}.purchase_price(id,i>=36,slot):0;}
 if(i<51){const Card& c=w.board[i-43];return c.present?c.artanis_guard:0;}
 if(i<58){const Card& c=w.board[i-50];return c.present?c.dark_container:0;}
 switch(i){case 58:return w.target.gold;case 59:return w.mobilized_count;case 60:return w.target_count;
  case 61:return w.war_brothers[0];case 62:return w.war_brothers[1];default:return w.steps;}
}
template<bool Compact,bool Rich=false,int DescriptorWidth=32,bool Histogram=false,bool DenseCounts=false,bool MenuUnits=false,bool RoleIds=false,bool Rewards=false> __device__ void observe(const World& w,const StaticTables& t,__half* features,int* templates,int16_t* units){
 // One warp owns a world, giving contiguous stores and unit-list reads.
 int lane=threadIdx.x;
 for(int i=lane;i<OBS_FLOATS;i+=32){float v=raw_feature(w,i);features[i+(Rich&&i>=OBS_GLOBAL?OBS_RICH:0)]=__float2half(copysignf(log1pf(fabsf(v)),v)*.2f);}
 if constexpr(Rich)for(int i=lane;i<OBS_RICH;i+=32){float v=rich_feature(w,t,i);features[OBS_GLOBAL+i]=__float2half(copysignf(log1pf(fabsf(v)),v)*.2f);}
 if constexpr(DenseCounts){
  // uint8 cells: a card count, or a menu vocabulary index with POLICY_UNIT_COUNT
  // reserved for units outside the static vocabulary (column 0 counts those).
  static_assert(sizeof(Card::units)/sizeof(Card::units[0])<=255,"dense counts are stored as uint8");
  static_assert(POLICY_UNIT_COUNT<255,"menu unit indices are stored as uint8");
  __shared__ unsigned counts[POLICY_UNIT_COUNT];
  auto* out=reinterpret_cast<uint8_t*>(units);
  for(int s=1;s<=7;s++){
   for(int u=lane;u<POLICY_UNIT_COUNT;u+=32)counts[u]=0;
   __syncwarp();
   const Card& c=w.board[s];
   if(c.present)for(int i=lane;i<c.unit_count;i+=32)atomicAdd(counts+POLICY_UNIT_INDEX[c.units[i]],1u);
   __syncwarp();
   for(int u=lane;u<POLICY_UNIT_COUNT;u+=32)out[(s-1)*POLICY_UNIT_COUNT+u]=counts[u];
   for(int column=lane;column<DescriptorWidth;column+=32){float sum=0;
    if(c.present)for(int i=0;i<c.unit_count;){int u=c.units[i],repeat=score_unit_run(c.units,c.unit_count,i);sum+=repeat*t.policy_descriptors[u*DescriptorWidth+column];}
    features[OBS_FLOATS+OBS_RICH+(s-1)*DescriptorWidth+column]=__float2half(c.present&&c.unit_count?sum/c.unit_count:0);
   }
   __syncwarp();
  }
  if constexpr(MenuUnits)if(lane<2*CHOICE_ROWS){
   // Exact option units; the fp16 log features cannot round-trip ids above 220.
   int row=lane/2,id=0;
   if(w.choice_count){const Choice& c=w.choices[w.choice_order[0]];if(row<c.count){const Option& o=c.options[row];id=lane%2?o.replacement:o.original;}}
   out[7*POLICY_UNIT_COUNT+lane]=id<=0?0:id<UNIT_COUNT&&POLICY_UNIT_INDEX[id]?POLICY_UNIT_INDEX[id]:POLICY_UNIT_COUNT;
  }
 }else if constexpr(Histogram){
  // Sparse histogram: all types fit because Card itself holds <=200 units.
  // Pack ID/count into one word; no prefix truncation or ordering semantics.
  __shared__ unsigned counts[UNIT_COUNT];
  __shared__ unsigned active[200],used;
  auto* out=reinterpret_cast<uint32_t*>(units);
  for(int s=1;s<=7;s++){
   for(int u=lane;u<UNIT_COUNT;u+=32)counts[u]=0;
   if(lane==0)used=0;
   __syncwarp();
   const Card& c=w.board[s];
   if(c.present)for(int i=lane;i<c.unit_count;i+=32){unsigned u=c.units[i];if(atomicAdd(counts+u,1u)==0)active[atomicAdd(&used,1u)]=u;}
   __syncwarp();
   for(int i=lane;i<200;i+=32)out[(s-1)*200+i]=i<used?active[i]|(counts[active[i]]<<16):0;
   __syncwarp();
  }
 }else if constexpr(Compact){
  for(int s=1;s<=7;s++){const Card& c=w.board[s];
   for(int column=lane;column<DescriptorWidth;column+=32){float sum=0;
    if(c.present)for(int i=0;i<c.unit_count;){int u=c.units[i],repeat=score_unit_run(c.units,c.unit_count,i);sum+=repeat*t.policy_descriptors[u*DescriptorWidth+column];}
    features[OBS_FLOATS+(Rich?OBS_RICH:0)+(s-1)*DescriptorWidth+column]=__float2half(c.present&&c.unit_count?sum/c.unit_count:0);
   }
   if(lane<4)units[(s-1)*4+lane]=c.present&&lane<c.unit_count?c.units[lane]:0;
  }
 }else for(int i=lane;i<OBS_UNITS;i+=32){const Card& c=w.board[i/200+1];int j=i%200;units[i]=c.present&&j<c.unit_count?c.units[j]:0;}
 if(lane<OBS_TEMPLATES){int id=0;
  if(lane<14)id=w.shop[lane+1];
  else if(lane<21){const Card& c=w.board[lane-13];if(c.present)id=c.template_id;}
  else if(w.choice_count){const Choice& c=w.choices[w.choice_order[0]];int row=lane-21;if(row<c.count&&(c.options[row].kind==1||c.options[row].kind==2))id=c.options[row].value;}
  templates[lane]=max(0,id);
 }
 if constexpr(RoleIds)if(lane<28){
  const Card& c=w.board[lane/4+1];int role=lane%4;
  // Ordered components, including the primary role. Never encode identity in fp16.
  templates[OBS_TEMPLATES+lane]=c.present?observed_role_id(c,role):0;
 }
 if constexpr(Rewards)for(int slot=lane;slot<80;slot+=32){
  int timing=slot/40,index=slot%40,count=timing?w.end_count:w.start_count;
  const PendingReward& reward=timing?w.end_rewards[index]:w.start_rewards[index];
  bool active=index<count&&reward.kind==2;
  templates[59+slot*5]=active?reward.template_id:0;
  templates[60+slot*5]=active?reward.remaining:0;
  templates[61+slot*5]=active?timing+1:0;
  templates[62+slot*5]=active?reward.serial:0;
  templates[63+slot*5]=active?w.round+reward.remaining:0;
 }
}
}
