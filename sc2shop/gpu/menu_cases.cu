// Offline device regression cases. This file is not linked into the runtime.
#include "choices.cuh"
using namespace tavern;
__global__ void choice_cases_kernel(World* worlds,StaticTables t,int* result){
 int i=blockIdx.x*blockDim.x+threadIdx.x;World& w=worlds[i];Engine e{w,t};int* out=result+i*12;
 Choice& first=e.new_choice(C_REMOVE_UPGRADE,3);
 int first_id=first.id;
 for(int row=0;row<CARD_UPGRADES;row++)e.choice_option(first,{3,row+1,101+row,row%2,1,0,0,0});
 out[0]=first.count;out[1]=first.options[9].value;
 e.close_choice(first_id);
 Choice& recycled=e.new_choice();
 e.choice_option(recycled,{1,2,1,9,1,0,0,0});
 e.choice_option(recycled,{2,3,999,1,1,0,0,0});
 e.choice_option(recycled,{0,0,999,9,1,0,0,0});
 out[2]=recycled.id;out[3]=recycled.options[0].boolean;out[4]=recycled.options[1].affected;
 out[5]=recycled.options[2].affected;out[6]=recycled.options[2].boolean;
 recycled.return_unselected=0;e.close_choice(recycled.id);
 for(int k=0;k<30;k++)e.new_choice();
 out[7]=w.choice_count;out[8]=e.new_choice().id;
 e.close_choice(11);out[9]=e.new_choice().id;
 int before=w.remaining[2];Choice& cards=w.choices[11];cards.selected=1;
 e.choice_option(cards,{1,2,1,0,1,0,0,0});e.choice_option(cards,{2,2,1,0,1,0,0,0});
 e.close_choice(11);out[10]=w.remaining[2]-before;
 out[11]=w.choice_count;
}
extern "C" void choice_cases(void* worlds,StaticTables* tables,void* result,int count,void* stream){
 choice_cases_kernel<<<count/32,32,0,(cudaStream_t)stream>>>((World*)worlds,*tables,(int*)result);
}
