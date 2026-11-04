// Share the exact environment transition implementation; only launch geometry differs.
#include "kernels.cu"
extern "C" void search_step_batch(void* worlds,StaticTables* tables,TrainingRules* rules,
 void* actions,void* rewards,void* dones,void* metrics,int n,int block,void* stream){
 transition_kernel<<<(n+block-1)/block,block,0,(cudaStream_t)stream>>>(
  (World*)worlds,*tables,*rules,(int64_t*)actions,(float*)rewards,(bool*)dones,(float*)metrics,n,false,nullptr);
}
