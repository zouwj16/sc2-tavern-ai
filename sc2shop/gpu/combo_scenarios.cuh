// Offline-only collection and synthetic reserve injection. No game rule changes.
__global__ void combo_info_kernel(const World* worlds,int* rows,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;const World& w=worlds[i];int* o=rows+i*10;
 for(int j=0;j<10;j++)o[j]=0;
 o[0]=w.round;o[1]=int(w.player[P_TIER]);o[2]=!w.done&&!pending(w)&&!w.player[P_FROZEN];
 for(int s=1;s<=7;s++){o[3]+=!w.board[s].present;if(live(w.board[s])){o[5]+=w.board[s].template_id==118;o[6]+=w.board[s].template_id==114;o[7]+=bool(w.board[s].flags&PROJECTION);}}
 for(int s=9;s<=14;s++){o[4]+=!w.shop[s];o[8]+=w.shop[s]==118;o[9]+=w.shop[s]==114;}
}
extern "C" void combo_info(void* worlds,void* rows,int n,void* stream){
 combo_info_kernel<<<(n+127)/128,128,0,(cudaStream_t)stream>>>((World*)worlds,(int*)rows,n);
}
__global__ void combo_prepare_kernel(World* worlds,StaticTables t,TrainingRules rules,int target,int* result,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;World& w=worlds[i];result[i]=0;
 if((target!=114&&target!=118)||w.done||pending(w)||w.player[P_FROZEN]||w.round<6||w.round>8)return;
 if(!(w.pack_mask&(1<<field(t,target,PACK))))return;
 int free[6],count=0;for(int s=9;s<=14;s++)if(!w.shop[s])free[count++]=s;
 if(!count)return;
 // One explicit synthetic extra copy, in an empty reserve slot. No tavern-tier gate.
 set_good(w,free[bounded(w,count)],target);result[i]=1;
 w.potential=rules.shaping?remaining_weight(w,rules)*Engine{w,t}.reward_score()/rules.scale:0;
}
extern "C" void combo_prepare(void* worlds,StaticTables* tables,TrainingRules* rules,int target,void* result,int n,void* stream){
 combo_prepare_kernel<<<(n+31)/32,32,0,(cudaStream_t)stream>>>((World*)worlds,*tables,*rules,target,(int*)result,n);
}
