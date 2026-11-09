#pragma once
// Optional, device-resident reset curriculum. Ordinary environments never call it.
__device__ int scenario_queens(const World& w){
 int count=0;for(int s=1;s<=7;s++)if(live(w.board[s]))for(int j=0;j<w.board[s].unit_count;j++)count+=w.board[s].units[j]==U_KerriganChar;
 return count;
}
__global__ void scenario_info_kernel(const World* worlds,int* info,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;const World& w=worlds[i];int* out=info+8*i;
 int free=0,reserve=0,board=0;for(int s=9;s<15;s++){free+=!w.shop[s];reserve+=w.shop[s]==76;}
 for(int s=1;s<=7;s++)board+=live(w.board[s])&&w.board[s].template_id==76;
 out[0]=w.round;out[1]=int(w.player[P_TIER]);out[2]=!w.done&&!pending(w)&&free>=2&&!scenario_queens(w)&&!w.player[P_FROZEN];
 out[3]=scenario_queens(w);out[4]=reserve;out[5]=board;out[6]=free;out[7]=w.done;
}
extern "C" void scenario_info(void* worlds,void* info,int n,void* stream){
 scenario_info_kernel<<<(n+127)/128,128,0,(cudaStream_t)stream>>>((World*)worlds,(int*)info,n);
}
__global__ void scenario_reset_kernel(World* worlds,const World* bank,int count,const bool* reset,int n,
 StaticTables t,TrainingRules rules,float probability,unsigned long long* stats,int* selected,int inject){
 int i=blockIdx.x;if(i>=n|| (reset&&!reset[i]))return;
 World& w=worlds[i];__shared__ int index;__shared__ uint64_t seed,episode;__shared__ int version;
 if(threadIdx.x==0){
  seed=w.seed;episode=w.episode;version=w.rule_version;
  curandStatePhilox4_32_10_t random;curand_init(seed^0x9e3779b97f4a7c15ULL,episode,0,&random);
  index=curand_uniform(&random)<=probability?int(curand(&random)%count):-1;
  if(selected)selected[i]=index;
  if(stats)atomicAdd(stats+(index<0?0:1),1ULL);
 }
 __syncthreads();if(index<0)return;
 auto* dst=reinterpret_cast<uint32_t*>(&w);const auto* src=reinterpret_cast<const uint32_t*>(bank+index);
 for(int j=threadIdx.x;j<sizeof(World)/4;j+=blockDim.x)dst[j]=src[j];
 __syncthreads();
 if(threadIdx.x==0){
  // Keep the target episode's identity, and give copies independent future RNG.
  w.seed=seed;w.episode=episode;w.rule_version=version;
  curand_init(seed^0xd1b54a32d192ed03ULL,episode,0,&w.rng);
  int amount=inject<0?0:inject?inject:randint(w,1,2),slots[6],free=0;
  for(int s=9;s<15;s++)if(!w.shop[s])slots[free++]=s;
  for(int j=0;j<amount&&free;j++){int k=bounded(w,free);set_good(w,slots[k],76);slots[k]=slots[--free];}
  // These are explicit synthetic extra copies, not purchases or pool draws.
  if(stats&&amount)atomicAdd(stats+1+amount,1ULL);
  w.potential=rules.shaping?remaining_weight(w,rules)*Engine{w,t}.reward_score()/rules.scale:0;
 }
}
extern "C" void scenario_reset(void* worlds,void* bank,int count,void* reset,int n,StaticTables* tables,
 TrainingRules* rules,float probability,void* stats,void* selected,int inject,void* stream){
 scenario_reset_kernel<<<n,32,0,(cudaStream_t)stream>>>((World*)worlds,(World*)bank,count,(bool*)reset,n,*tables,*rules,probability,(unsigned long long*)stats,(int*)selected,inject);
}
__global__ void prepared_scene_valid_kernel(const World* worlds,bool* valid,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;const World& w=worlds[i];
 valid[i]=!w.done&&!pending(w)&&w.round>=1&&w.round<=TRAINING_ROUNDS&&w.player[P_TIER]>=1&&w.player[P_TIER]<=6;
}
extern "C" void prepared_scene_valid(void* worlds,void* valid,int n,void* stream){
 prepared_scene_valid_kernel<<<(n+127)/128,128,0,(cudaStream_t)stream>>>((World*)worlds,(bool*)valid,n);
}
