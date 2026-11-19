#include "session.cuh"
using namespace tavern;
#include "scenario_reset.cuh"
#include "combo_scenarios.cuh"

// These bootstrap kernels expose the actual device storage; later transition
// kernels share it without serializing Python state between actions.
__device__ int draw_cooperative(World& w,const StaticTables& t,int tier,unsigned races){
 const int lane=threadIdx.x;
 constexpr int ITEMS=(TEMPLATE_COUNT+31)/32;
 int weights[ITEMS],total=0;
 #pragma unroll
 for(int k=0;k<ITEMS;k++){
  int id=lane+32*k;
  weights[k]=(id>0&&id<TEMPLATE_COUNT&&eligible(t,id,tier,races))?w.remaining[id]:0;
  total+=weights[k];
 }
 int prefix=total;
 for(int d=1;d<32;d*=2){int previous=__shfl_up_sync(0xffffffff,prefix,d);if(lane>=d)prefix+=previous;}
 int all=__shfl_sync(0xffffffff,prefix,31);
 if(!all)return 0;
 int ticket=lane==0?bounded(w,all):0;ticket=__shfl_sync(0xffffffff,ticket,0);
 int owner=__ffs(__ballot_sync(0xffffffff,ticket>=prefix-total&&ticket<prefix))-1;
 int selected=0;
 if(lane==owner){
  ticket-=prefix-total;
  for(int k=0;k<ITEMS;k++){if(ticket<weights[k]){selected=lane+32*k;w.remaining[selected]--;break;}ticket-=weights[k];}
 }
 return __shfl_sync(0xffffffff,selected,owner);
}
__global__ void reset_base_kernel(World* worlds,StaticTables t,const uint64_t* seeds,const int* heroes,const int* packs,int count,int version){
 int i=blockIdx.x,lane=threadIdx.x;World& w=worlds[i];
 if(lane==0){
  w.seed=seeds[i];w.episode=0;curand_init(w.seed,0,0,&w.rng);
  w.round=1;w.steps=w.done=w.phase=w.next_shop_id=w.next_board_id=0;
  w.hero=heroes[i];w.pack_mask=packs[i];w.rule_version=version;w.potential=0;
  w.turn_steps=w.forced_turns=0;
  w.choice_count=w.last_choice_id=w.target_count=w.start_count=w.end_count=w.greedy_serial=0;
  w.temporary_count=w.testing_count=w.mobilized_count=w.highest_hatched=0;
  w.candidate_count=w.conditional_discover_count=w.nagito_first=0;w.triple_draw_index=3;
  w.target={};w.selection={};w.war_brothers[0]=w.war_brothers[1]=0;
 }
 for(int j=lane;j<PLAYER_COUNT;j+=32)w.player[j]=t.player_defaults[j];
 for(int j=lane;j<POSITION_COUNT;j+=32)w.positions[j]=t.position_defaults[j];
 for(int j=lane;j<HERO_FIELDS;j+=32)w.hero_state[j]=0;
 if(lane<15)w.shop[lane]=w.shop_ids[lane]=0;
 if(lane<8){w.board[lane].present=w.board[lane].template_id=0;w.retired[lane].present=w.retired[lane].template_id=0;}
 if(lane<4)w.operations[lane]=w.previous_operations[lane]=0;
 if(lane<TRAINING_ROUNDS)w.round_scores[lane]=0;
 for(int id=lane;id<TEMPLATE_COUNT;id+=32){w.remaining[id]=(packs[i]&(1<<field(t,id,PACK)))?max(0,t.pool_copies[id]):0;w.narud_destroyed[id]=w.hero_purchased[id]=0;}
 for(int j=lane;j<101;j+=32)w.upgrade_counts[j]=0;
 for(int j=0;j<31;j++)for(int row=lane;row<CHOICE_ROWS;row+=32)w.choice_memory_affected[j][row]=w.choice_memory_boolean[j][row]=0;
 if(lane<5)w.conditional_discover_templates[lane]=0;
 __syncwarp();
 for(int slot=1;slot<=3;slot++){
  int id=draw_cooperative(w,t,1,15);
  if(lane==0)set_good(w,slot,id);
 }
}
__global__ void export_base_kernel(const World* worlds,int* pool,int* shop,float* players,int count){
 int w=blockIdx.x;
 for(int i=threadIdx.x;i<TEMPLATE_COUNT;i+=blockDim.x)pool[w*TEMPLATE_COUNT+i]=worlds[w].remaining[i];
 for(int i=threadIdx.x;i<15;i+=blockDim.x)shop[w*15+i]=worlds[w].shop[i];
 for(int i=threadIdx.x;i<PLAYER_COUNT;i+=blockDim.x)players[w*PLAYER_COUNT+i]=worlds[w].player[i];
}
__global__ void draw_kernel(World* worlds,StaticTables tables,int* output,int count,int draws,int tier,unsigned races){
 int w=blockIdx.x;
 for(int i=0;i<draws;i++){
  int id=draw_cooperative(worlds[w],tables,tier,races);
  if(threadIdx.x==0)output[w*draws+i]=id;
 }
}
extern "C" size_t world_bytes(){return sizeof(World);}
extern "C" void reset_base_batch(void* worlds,StaticTables* tables,const void* seeds,const void* heroes,const void* packs,int count,int version,void* stream){
 reset_base_kernel<<<count,32,0,(cudaStream_t)stream>>>((World*)worlds,*tables,(const uint64_t*)seeds,(const int*)heroes,(const int*)packs,count,version);
}
extern "C" void export_base_batch(void* worlds,void* pool,void* shop,void* players,int count,void* stream){
 export_base_kernel<<<count,128,0,(cudaStream_t)stream>>>((World*)worlds,(int*)pool,(int*)shop,(float*)players,count);
}
extern "C" void draw_batch(void* worlds,StaticTables* tables,void* output,int count,int draws,int tier,unsigned races,void* stream){
 draw_kernel<<<count,32,0,(cudaStream_t)stream>>>((World*)worlds,*tables,(int*)output,count,draws,tier,races);
}

__global__ void reset_full_kernel(World* worlds,StaticTables t,const uint64_t* seeds,const int* heroes,const int* packs,int n,TrainingRules rules){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 World& w=worlds[i];initialize_episode(w,t,seeds[i],0,heroes[i],packs[i],0);
 w.potential=rules.shaping?remaining_weight(w,rules)*Engine{w,t}.reward_score()/rules.scale:0;
}
template<bool Compact,bool Rich=false,int DescriptorWidth=32,bool Histogram=false,bool DenseCounts=false,bool MenuUnits=false,bool RoleIds=false,bool Rewards=false,bool HeroMemories=false> __global__ void observation_kernel(World* worlds,StaticTables t,TrainingRules rules,__half* features,int* templates,int16_t* units,bool* mask,int n){
 int i=blockIdx.x;World& w=worlds[i];
 auto* unit_row=Histogram?reinterpret_cast<int16_t*>(reinterpret_cast<uint32_t*>(units)+i*1400):units+i*(Compact?28:OBS_UNITS);
 if constexpr(DenseCounts)unit_row=reinterpret_cast<int16_t*>(reinterpret_cast<uint8_t*>(units)+i*(7*POLICY_UNIT_COUNT+(MenuUnits?2*CHOICE_ROWS:0)));
 auto* row=templates+i*(OBS_TEMPLATES+(RoleIds?28:0)+(Rewards?400:0)+(HeroMemories?POLICY_UNIT_COUNT+316:0));
 observe<Compact,Rich,DescriptorWidth,Histogram,DenseCounts,MenuUnits,RoleIds,Rewards>(w,t,features+i*(OBS_FLOATS+(Compact?7*DescriptorWidth:0)+(Rich?OBS_RICH:0)),row,unit_row);
 if constexpr(HeroMemories){
  auto* memory=row+459;for(int j=threadIdx.x;j<POLICY_UNIT_COUNT+316;j+=32)memory[j]=0;__syncwarp();
  for(int j=threadIdx.x;j<w.hero_state[H_SCIENCE_COUNT];j+=32)if(w.hero_units[j])atomicAdd(memory+POLICY_UNIT_INDEX[w.hero_units[j]],1);
  if(w.hero==39||w.hero==56)for(int j=threadIdx.x;j<w.temporary_count;j+=32)atomicAdd(memory+POLICY_UNIT_INDEX[w.temporary_units[j]],1);
  for(int j=threadIdx.x;j<w.hero_state[H_MEDIVAC_COUNT];j+=32)atomicAdd(memory+POLICY_UNIT_COUNT+w.hero_stock[j],1);
  if(w.hero==60)for(int j=threadIdx.x;j<15;j+=32)memory[POLICY_UNIT_COUNT+301+j]=w.hero_catalog[w.hero_offers[j/3]][j%3];
 }
 if(threadIdx.x==0){Engine e{w,t};e.episode_rounds=rules.episode_rounds;training_mask(e,mask+i*ACTIONS,rules);}
}
extern "C" void observe_heroes63_batch(void* worlds,StaticTables* tables,TrainingRules* rules,void* features,void* templates,void* units,void* mask,int n,void* stream){
 observation_kernel<true,true,32,false,true,true,true,true,true><<<n,32,0,(cudaStream_t)stream>>>((World*)worlds,*tables,*rules,(__half*)features,(int*)templates,(int16_t*)units,(bool*)mask,n);
}
extern "C" void observe_rewards_batch(void* worlds,StaticTables* tables,TrainingRules* rules,void* features,void* templates,void* units,void* mask,int n,void* stream){
 observation_kernel<true,true,32,false,true,true,true,true><<<n,32,0,(cudaStream_t)stream>>>((World*)worlds,*tables,*rules,(__half*)features,(int*)templates,(int16_t*)units,(bool*)mask,n);
}

// A rule edition changes reward potential, never the episode or its RNG.
__global__ void rebase_reward_kernel(World* worlds,StaticTables t,TrainingRules rules,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 World& w=worlds[i];w.potential=(!w.done&&rules.shaping)?remaining_weight(w,rules)*Engine{w,t}.reward_score()/rules.scale:0;
}
extern "C" void rebase_reward_batch(void* worlds,StaticTables* tables,TrainingRules* rules,int n,void* stream){
 rebase_reward_kernel<<<(n+127)/128,128,0,(cudaStream_t)stream>>>((World*)worlds,*tables,*rules,n);
}
__global__ void transition_kernel(World* worlds,StaticTables t,TrainingRules rules,const int64_t* actions,float* rewards,bool* dones,float* metrics,int n,bool autoreset,const int64_t* order,World* snapshots=nullptr,int* ended=nullptr,float* reports=nullptr,const float* race_values=nullptr){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;if(order)i=order[i];World& w=worlds[i];Engine e{w,t};
 e.episode_rounds=rules.episode_rounds;
 if(ended)ended[i]=0;
 if(w.done&&!autoreset){rewards[i]=0;dones[i]=true;return;}
 if(snapshots)e.round_end=snapshots+i;
 if(reports){e.round_metrics=reports+i*rules.episode_rounds*56;e.race_values=race_values;}
 int old_round=w.round;bool was_pending=pending(w);float before=w.potential;
 int action=actions[i];
 if(!(action==HERO_SKILL_ACTION&&science_vessel_skill_delayed(w,rules))&&
    !(action==CHOICE_FOOTER_ACTION&&oracle_skill_cancel(w)))e.apply(action);
 w.steps++;
 if(w.round!=old_round||w.done)w.turn_steps=0;
 else {w.turn_steps+=!was_pending;if(rules.turn_limit&&w.turn_steps>=rules.turn_limit&&!pending(w)){e.apply(0);w.turn_steps=0;w.forced_turns++;}}
 float reward=0;if((w.round!=old_round||w.done)&&old_round<=TRAINING_ROUNDS){reward=rules.weights[old_round-1]*e.completed_reward;reward-=rules.floor_coefficient*fmaxf(0,rules.floor[old_round-1]-w.last_public_score)*rules.weights[old_round-1];}
 if(ended&&(w.round!=old_round||w.done))ended[i]=old_round;
 float parts[8];float power=w.done?w.round_scores[round_score_slot(w.round)]:e.score(parts);w.potential=(!w.done&&rules.shaping)?remaining_weight(w,rules)*e.reward_score(parts)/rules.scale:0;
 rewards[i]=reward/rules.scale+w.potential-before;dones[i]=w.done;
 float* m=metrics+i*8;m[0]=w.round;m[1]=power;m[2]=w.steps;m[3]=w.forced_turns;m[4]=w.hero;m[5]=w.episode;m[6]=w.choice_count;m[7]=w.done;
 if(w.done&&autoreset){uint64_t seed=w.seed,episode=w.episode+1;int packs=w.pack_mask,version=w.rule_version;int hero=next_hero(w,rules);initialize_episode(w,t,seed,episode,hero,packs,version);w.potential=rules.shaping?remaining_weight(w,rules)*e.reward_score()/rules.scale:0;}
}
extern "C" int observation_floats(){return OBS_FLOATS;}
extern "C" int configure_device(int stack_bytes){return int(cudaDeviceSetLimit(cudaLimitStackSize,stack_bytes));}
extern "C" void reset_full_batch(void* worlds,StaticTables* tables,TrainingRules* rules,void* seeds,void* heroes,void* packs,int n,void* stream){
 reset_full_kernel<<<(n+127)/128,128,0,(cudaStream_t)stream>>>((World*)worlds,*tables,(const uint64_t*)seeds,(const int*)heroes,(const int*)packs,n,*rules);
}
extern "C" void observe_batch(void* worlds,StaticTables* tables,TrainingRules* rules,void* features,void* templates,void* units,void* mask,int n,void* stream){
 observation_kernel<false><<<n,32,0,(cudaStream_t)stream>>>((World*)worlds,*tables,*rules,(__half*)features,(int*)templates,(int16_t*)units,(bool*)mask,n);
}
extern "C" void observe_compact_batch(void* worlds,StaticTables* tables,TrainingRules* rules,void* features,void* templates,void* units,void* mask,int n,void* stream){
 observation_kernel<true><<<n,32,0,(cudaStream_t)stream>>>((World*)worlds,*tables,*rules,(__half*)features,(int*)templates,(int16_t*)units,(bool*)mask,n);
}
extern "C" void observe_rich_batch(void* worlds,StaticTables* tables,TrainingRules* rules,void* features,void* templates,void* units,void* mask,int n,void* stream){
 observation_kernel<true,true><<<n,32,0,(cudaStream_t)stream>>>((World*)worlds,*tables,*rules,(__half*)features,(int*)templates,(int16_t*)units,(bool*)mask,n);
}
extern "C" void observe_rich128_batch(void* worlds,StaticTables* tables,TrainingRules* rules,void* features,void* templates,void* units,void* mask,int n,void* stream){
 observation_kernel<true,true,128><<<n,32,0,(cudaStream_t)stream>>>((World*)worlds,*tables,*rules,(__half*)features,(int*)templates,(int16_t*)units,(bool*)mask,n);
}
extern "C" void observe_histogram_batch(void* worlds,StaticTables* tables,TrainingRules* rules,void* features,void* templates,void* units,void* mask,int n,void* stream){
 observation_kernel<true,true,0,true><<<n,32,0,(cudaStream_t)stream>>>((World*)worlds,*tables,*rules,(__half*)features,(int*)templates,(int16_t*)units,(bool*)mask,n);
}
extern "C" void observe_countdense_batch(void* worlds,StaticTables* tables,TrainingRules* rules,void* features,void* templates,void* units,void* mask,int n,void* stream){
 observation_kernel<true,true,32,false,true><<<n,32,0,(cudaStream_t)stream>>>((World*)worlds,*tables,*rules,(__half*)features,(int*)templates,(int16_t*)units,(bool*)mask,n);
}
extern "C" void observe_countdense_menu_batch(void* worlds,StaticTables* tables,TrainingRules* rules,void* features,void* templates,void* units,void* mask,int n,void* stream){
 observation_kernel<true,true,32,false,true,true><<<n,32,0,(cudaStream_t)stream>>>((World*)worlds,*tables,*rules,(__half*)features,(int*)templates,(int16_t*)units,(bool*)mask,n);
}
extern "C" void observe_roleids_batch(void* worlds,StaticTables* tables,TrainingRules* rules,void* features,void* templates,void* units,void* mask,int n,void* stream){
 observation_kernel<true,true,32,false,true,true,true><<<n,32,0,(cudaStream_t)stream>>>((World*)worlds,*tables,*rules,(__half*)features,(int*)templates,(int16_t*)units,(bool*)mask,n);
}
extern "C" void step_batch(void* worlds,StaticTables* tables,TrainingRules* rules,void* actions,void* rewards,void* dones,void* metrics,int n,bool autoreset,void* order,void* stream){
 // Trained late-game worlds favor one warp per block and original world order.
 transition_kernel<<<(n+31)/32,32,0,(cudaStream_t)stream>>>((World*)worlds,*tables,*rules,(const int64_t*)actions,(float*)rewards,(bool*)dones,(float*)metrics,n,autoreset,(const int64_t*)order);
}
extern "C" void evaluate_step_batch(void* worlds,StaticTables* tables,TrainingRules* rules,void* actions,void* rewards,void* dones,void* metrics,int n,void* snapshots,void* ended,void* stream){
 transition_kernel<<<(n+127)/128,128,0,(cudaStream_t)stream>>>((World*)worlds,*tables,*rules,(const int64_t*)actions,(float*)rewards,(bool*)dones,(float*)metrics,n,false,nullptr,(World*)snapshots,(int*)ended);
}

extern "C" void evaluate_metrics_step_batch(void* worlds,StaticTables* tables,TrainingRules* rules,void* actions,void* rewards,void* dones,void* metrics,int n,void* reports,void* race_values,void* stream){
 transition_kernel<<<(n+127)/128,128,0,(cudaStream_t)stream>>>((World*)worlds,*tables,*rules,(const int64_t*)actions,(float*)rewards,(bool*)dones,(float*)metrics,n,false,nullptr,nullptr,nullptr,(float*)reports,(const float*)race_values);
}
