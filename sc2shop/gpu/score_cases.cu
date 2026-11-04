// Offline reference cases only. This module is never loaded by training.
#include "session.cuh"
using namespace tavern;
__global__ void score_cases_kernel(World* worlds,StaticTables t,const int* cases,float* result,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;World& w=worlds[i];
 for(int j=0;j<POSITION_COUNT;j++)w.positions[j]=t.position_defaults[j];
 w.hero_state[H_FORGE_POINTS]=80;w.temporary_count=0;
 for(int s=1;s<=7;s++){
  const int* row=cases+(i*7+s-1)*224;Card& c=w.board[s];c.present=0;if(!row[0])continue;
  make_card(c,t,row[0],s);c.unit_count=row[1];c.upgrade_count=row[2];c.flags=row[3];c.custom[21]=row[4];c.custom[25]=row[5];
  pos(w,"gv_献祭卡牌额外资源",s)=row[6];pos(w,"gv_献祭生命值",s)=row[7];c.artanis_guard=row[8];
  for(int j=0;j<c.unit_count;j++)c.units[j]=row[14+j];for(int j=0;j<c.upgrade_count;j++)c.upgrades[j]=row[214+j];
 }
 result[i]=Engine{w,t}.score();
}
extern "C" void score_cases(void* worlds,StaticTables* tables,void* cases,void* result,int n,void* stream){
 score_cases_kernel<<<(n+127)/128,128,0,(cudaStream_t)stream>>>((World*)worlds,*tables,(const int*)cases,(float*)result,n);
}
