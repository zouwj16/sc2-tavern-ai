#include "state.cuh"
#include <cstddef>
using namespace tavern;

struct Search {
 float *prior,*value,*reward,*total;
 int *visits,*node_visits,*children,*outcomes,*path,*path_action,*length,*leaf,*fresh,*action;
 bool *terminal;
 const World* roots;
 const unsigned long long* root_ids;
 int batch,nodes,depth,chance,topk;
 float exploration,floor,confidence;
 unsigned long long seed;
};
__device__ unsigned long long scramble(unsigned long long x){
 x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
 x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);
}
__global__ void node_init(Search s,const float* p,const float* v,const float* r,const bool* done,int node){
 int b=blockIdx.x,a=threadIdx.x;if(a>=65)return;
 int n=b*s.nodes+node;if(node&&!s.fresh[b])return;
 float pi=p[b*65+a],maximum=pi;int rank=0;
 for(int k=0;k<65;k++){rank+=p[b*65+k]>pi||(p[b*65+k]==pi&&k<a);maximum=fmaxf(maximum,p[b*65+k]);}
 bool gated=node==0&&maximum>=s.confidence;
 s.prior[n*65+a]=(rank==0||(!gated&&rank<s.topk&&pi>=s.floor))?pi:0;
 if(a==0){bool ended=node?(done&&done[b]):s.roots[b].done;s.value[n]=ended?0:v[b];s.reward[n]=r?r[b]:0;s.terminal[n]=ended;}
}
__global__ void select_leaf(Search s,int simulation){
 int b=blockIdx.x*blockDim.x+threadIdx.x;if(b>=s.batch)return;
 int node=0,depth=0;s.fresh[b]=0;s.action[b]=0;
 int root_actions=0;for(int a=0;a<65;a++)root_actions+=s.prior[b*s.nodes*65+a]>0;
 if(root_actions<=1){s.leaf[b]=0;s.length[b]=0;return;}
 while(depth<s.depth&&!s.terminal[b*s.nodes+node]){
  int n=b*s.nodes+node,base=n*65,best=-1;float best_score=-1e30f;
  float lo=s.value[n],hi=lo;
  for(int a=0;a<65;a++)if(s.prior[base+a]>0&&s.visits[base+a]){float q=s.total[base+a]/s.visits[base+a];lo=fminf(lo,q);hi=fmaxf(hi,q);}
  float scale=fmaxf(1.f,hi-lo),root=sqrtf(float(max(1,s.node_visits[n])));
  for(int a=0;a<65;a++)if(s.prior[base+a]>0){
   int count=s.visits[base+a];float q=count?s.total[base+a]/count:s.value[n];
   float score=(q-s.value[n])/scale+s.exploration*s.prior[base+a]*root/(1+count);
   if(score>best_score){best_score=score;best=a;}
  }
  int edge=base+best,count=s.outcomes[edge],child;
  if(count<s.chance){
   child=simulation+1;s.children[edge*s.chance+count]=child;s.outcomes[edge]++;
   s.fresh[b]=1;s.action[b]=best;
   // Parent state is gathered before the new child is materialized.
   s.leaf[b]=node;s.path_action[b*s.depth+depth]=best;s.path[b*s.depth+depth++]=child;break;
  }
  int outcome=scramble(s.seed^(s.root_ids[b]<<32)^(simulation*131+depth))%count;
  child=s.children[edge*s.chance+outcome];s.path_action[b*s.depth+depth]=best;s.path[b*s.depth+depth++]=child;node=child;
 }
 if(!s.fresh[b])s.leaf[b]=node;
 s.length[b]=depth;
}
__global__ void gather_world(Search s,const World* tree,World* work,int simulation){
 int b=blockIdx.x;const unsigned char* src=(const unsigned char*)(tree+b*s.nodes+s.leaf[b]);
 unsigned char* dst=(unsigned char*)(work+b);
 for(int i=threadIdx.x;i<sizeof(World);i+=blockDim.x)dst[i]=src[i];
 __syncthreads();
 if(threadIdx.x==0){
  if(s.fresh[b])curand_init(scramble(s.seed^(s.root_ids[b]<<32)^simulation),0,0,&work[b].rng);
  else work[b].done=1;
 }
}
__global__ void scatter_world(Search s,World* tree,const World* work,int node){
 int b=blockIdx.x;if(!s.fresh[b])return;
 unsigned char* dst=(unsigned char*)(tree+b*s.nodes+node);const unsigned char* src=(const unsigned char*)(work+b);
 for(int i=threadIdx.x;i<sizeof(World);i+=blockDim.x)dst[i]=src[i];
}
__global__ void backup(Search s,int simulation){
 int b=blockIdx.x*blockDim.x+threadIdx.x;if(b>=s.batch)return;
 int leaf=s.fresh[b]?simulation+1:s.leaf[b];float g=s.value[b*s.nodes+leaf];
 for(int d=s.length[b]-1;d>=0;d--){
  int child=s.path[b*s.depth+d],parent=d?s.path[b*s.depth+d-1]:0;
  g+=s.reward[b*s.nodes+child];int base=(b*s.nodes+parent)*65;
  int edge=base+s.path_action[b*s.depth+d];
  s.visits[edge]++;s.total[edge]+=g;
  s.node_visits[b*s.nodes+parent]++;
 }
}
__global__ void root_action(Search s,int* actions,int mode){
 int b=blockIdx.x*blockDim.x+threadIdx.x;if(b>=s.batch)return;
 int base=b*s.nodes*65,best=0;float score=-1e30f;
 for(int a=0;a<65;a++)if(s.prior[base+a]>0){
  int count=s.visits[base+a];float q=count?s.total[base+a]/count:s.value[b*s.nodes];
  float x=mode?q:float(count);
  if(x>score||(x==score&&s.prior[base+a]>s.prior[base+best])){best=a;score=x;}
 }
 actions[b]=best;
}
extern "C" void search_init(Search* s,void* p,void* v,void* r,void* done,int node,void* stream){node_init<<<s->batch,96,0,(cudaStream_t)stream>>>(*s,(float*)p,(float*)v,(float*)r,(bool*)done,node);}
extern "C" void search_select(Search* s,void* tree,void* work,int simulation,void* stream){select_leaf<<<(s->batch+63)/64,64,0,(cudaStream_t)stream>>>(*s,simulation);gather_world<<<s->batch,256,0,(cudaStream_t)stream>>>(*s,(World*)tree,(World*)work,simulation);}
extern "C" void search_backup(Search* s,void* tree,void* work,int simulation,void* stream){scatter_world<<<s->batch,256,0,(cudaStream_t)stream>>>(*s,(World*)tree,(World*)work,simulation+1);backup<<<(s->batch+63)/64,64,0,(cudaStream_t)stream>>>(*s,simulation);}
extern "C" void search_action(Search* s,void* actions,int mode,void* stream){root_action<<<(s->batch+63)/64,64,0,(cudaStream_t)stream>>>(*s,(int*)actions,mode);}
__global__ void independent_rng(World* worlds,int n,int branches,const unsigned long long* ids,unsigned long long seed){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)curand_init(scramble(seed^(ids[i/branches]*branches+i%branches)),0,0,&worlds[i].rng);
}
extern "C" void search_reseed(void* worlds,int n,int branches,void* ids,unsigned long long seed,void* stream){independent_rng<<<(n+127)/128,128,0,(cudaStream_t)stream>>>((World*)worlds,n,branches,(unsigned long long*)ids,seed);}
extern "C" size_t search_rng_offset(){return offsetof(World,rng);}
extern "C" size_t search_rng_bytes(){return sizeof(World::rng);}

extern "C" size_t search_done_offset(){return offsetof(World,done);}
extern "C" size_t search_round_offset(){return offsetof(World,round);}

// Outcomes with equal state and reward share descendants. The sample slots remain
// duplicated, preserving empirical chance probabilities. Only RNG is hidden.
__global__ void merge_outcomes(Search s,const World* tree,const World* work,const float* rewards){
 int b=blockIdx.x;if(!s.fresh[b])return;
 int edge=(b*s.nodes+s.leaf[b])*65+s.action[b],count=s.outcomes[edge];
 __shared__ int equal;
 const unsigned char* fresh=(const unsigned char*)(work+b);
 for(int k=0;k<count-1;k++){
  int child=s.children[edge*s.chance+k];
  const unsigned char* old=(const unsigned char*)(tree+b*s.nodes+child);
  if(threadIdx.x==0)equal=rewards[b]==s.reward[b*s.nodes+child];__syncthreads();
  bool same=true;
  for(int i=threadIdx.x;i<sizeof(World);i+=blockDim.x)
   if((i<offsetof(World,rng)||i>=offsetof(World,rng)+sizeof(World::rng))&&fresh[i]!=old[i])same=false;
  if(!same)atomicExch(&equal,0);__syncthreads();
  bool matched=equal;__syncthreads();
  if(matched){
   if(threadIdx.x==0){s.children[edge*s.chance+count-1]=child;s.fresh[b]=0;s.leaf[b]=child;s.path[b*s.depth+s.length[b]-1]=child;}
   return;
  }
 }
}
extern "C" void search_merge(Search* s,void* tree,void* work,void* rewards,void* stream){merge_outcomes<<<s->batch,256,0,(cudaStream_t)stream>>>(*s,(World*)tree,(World*)work,(float*)rewards);}
