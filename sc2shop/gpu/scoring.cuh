#pragma once
#include "economy.cuh"
namespace tavern {
struct ScoreScene {float ground_coefficient,crowd[23],coverage,battlefield,hyperion;int golden,reactors,tech,dual_addons,projection_source,queen_slot,queen_count;};
// Repeated adjacent IDs contribute linearly within a card. Consume the run
// once, preserving the environment's unit order and all distinct unit types.
__device__ int score_unit_run(const uint16_t* units,int n,int& cursor){int start=cursor;while(++cursor<n&&units[cursor]==units[start]){}return cursor-start;}
__device__ bool score_active(const StaticTables& t,int u){return (*t.active_upgrades)&(uint64_t(1)<<u);}
__device__ bool range_buff(int u){return u==5||u==7||u==11||u==22||u==36||u==40;}
__device__ bool tank_negative(int u){return u==12||u==13||u==22||u==27;}
__device__ bool kerrigan_unit(int u){return u==U_KerriganChar||u==U_KerriganGhostLab;}
__device__ float extra_range(const Engine& e,const Card& card,const int* counts,int u){
 const auto& t=e.t;int f=t.unit_flags[u];if(!(f&(1<<11)))return 0;
 float value=0;for(int upgrade:{11,36,40})if(score_active(t,upgrade))value+=counts[upgrade]*(upgrade==40?.5f:1.f);
 if(score_active(t,7)&&counts[7])value+=2.5f;if((f&(1<<2))&&score_active(t,22))value+=2*counts[22];
 if(counts[5]&&score_active(t,5)&&(f&(1<<10))&&!(f&(1<<9)))value+=2.f;
 if(e.w.hero==36&&((f&(1<<10))||t.score_units[u*8+6]||counts[5]))value+=1.f;
 if(e.w.hero==20){int n=0;for(int j=0;j<card.upgrade_count;j++)n+=!tank_negative(card.upgrades[j]);value+=1.5f*(n/2);}return value+(card.custom[21]>=8?1.f:0.f);
}
__device__ float crowd_integral(float n){if(n<=60)return n;float x=n-60;return 60+.2f*x+24*(1-expf(-x/30));}
__device__ float reward_value(const StaticTables& t,const ScoreScene& scene,int u){return t.reward_values[u]*(t.score_units[u*8+4]?scene.ground_coefficient:1.f)*scene.crowd[t.crowd_index[u]]*(u==U_SJHyperion?scene.hyperion:1.f);}
__device__ float health_power(const StaticTables& t,const ScoreScene& scene,int slot,int u,float health,float value){
 health=fmaxf(0,health);
 if(u==U_KerriganGhostLab)return (fminf(health,5000)+.5f*fmaxf(health-5000,0))*value/economic(t,u);
 float cap=t.score_parameters[1];if(cap>0)health=fminf(health,cap)+fmaxf(health-cap,0)*t.score_parameters[2];
 return (1.5f*fminf(health,5000)+fmaxf(health-5000,0)+(u==U_KerriganChar&&slot==scene.queen_slot&&scene.queen_count?t.score_parameters[0]/scene.queen_count:0))*value/economic(t,u);
}
__device__ float projection(const Card& c,const ScoreScene& scene){return (c.flags&PROJECTION)?fmaxf(0,.05f+.1f*c.custom[25]+.15f*scene.projection_source):0;}
__device__ float sunshine_curve(float hp){if(hp<=50)return 0;if(hp<400)return (hp-50)/3500;if(hp<1000)return .1f+(hp-400)/6000;if(hp<3000)return .2f+(hp-1000)/20000;return .3f;}
__device__ float sunshine_unit(const Engine& e,const ScoreScene& scene,const Card& c,const int* counts,int u,float sacrifice_health,float energy,bool has_kerrigan){
 const auto& t=e.t;int hero=e.w.hero,flags=t.unit_flags[u];float life=t.unit_values[u*4+2],shield=t.unit_values[u*4+3];
 bool special=hero==11||has_kerrigan||c.custom[21]||(c.flags&PROJECTION)||scene.coverage||counts[6]||counts[7]||counts[12]||counts[13]||counts[19]||counts[30]||counts[39];
 if(!special){if(hero==13){life=floorf(life*1.4f);shield=floorf(shield*1.4f);}return sunshine_curve(fminf(500000,fmaxf(1,int(life)))+fminf(500000,fmaxf(0,int(shield))));}
 float percent=100+40*counts[13]+20*counts[30]+30*counts[39]+2*min(max(c.custom[21],0),8);
 if(hero!=20)percent-=20*counts[12];percent+=10*(1+scene.golden)*counts[6];
 if(!(flags&(1<<11))&&counts[7])percent+=20;
 bool ground=flags&(1<<9);
 if(hero==11&&ground)percent+=.5f*e.w.hero_state[H_FORGE_POINTS];
 if(!kerrigan_unit(u))percent+=int(projection(c,scene)*100+.5f);
 int p=int(percent),factor=hero==13?14:10;int hp=int(life+(kerrigan_unit(u)?sacrifice_health:0));
 float extra=100*scene.coverage*t.score_units[u*8+3];if(!(flags&(1<<7))&&counts[19])extra+=5*energy;
 hp=min(500000,max(1,int(floorf(floorf(float(hp)*p/100)*factor/10))));
 int shields=(shield>0||extra>0)?min(500000,max(1,int(floorf((floorf(shield*p/100)+int(extra))*factor/10)))):0;
 return sunshine_curve(hp+shields);
}
__device__ float native_flat(int u,bool tank){
 if(range_buff(u))return 0;if(tank&&(u==12||u==13))return .2f;
 switch(u){case 4:case 8:case 9:return .2f;case 10:case 16:case 21:case 39:return .15f;case 17:return .125f;case 34:return .05f;default:return .1f;}
}
__device__ float coefficient(const Engine& e,const Card& c,const int* counts,int race,int upgrade,int u){
 const auto& t=e.t;int edition=(e.w.hero==20?4:0)+race;float value=t.buff_coefficients[(edition*41+upgrade)*UNIT_COUNT+u];
 if(upgrade==2&&!t.airdrop_overrides[u]){
  if(t.score_units[u*8]+extra_range(e,c,counts,u)>t.score_parameters[3])return t.score_parameters[4];
  float short_value=t.score_parameters[5];return isnan(short_value)?value:short_value;
 }return value;
}
__device__ void hero_combat_counts(const World& w,int* counts){
 if(w.hero==50&&w.hero_state[H_GHOST_EMP])counts[3]++;
 if(w.hero==62){const int upgrades[]={11,20,18,30};for(int r=0;r<4;r++)if(w.hero_state[H_ZERATUL_DONE0+r])counts[upgrades[r]]++;}
}
__device__ float card_score(const Engine& e,const ScoreScene& scene,const Card& c,int slot,const uint16_t* units,int n){
 const auto& t=e.t;const auto& w=e.w;int counts[41]={},active[41]={};for(int i=0;i<c.upgrade_count;i++)counts[c.upgrades[i]]++;
 hero_combat_counts(w,counts);for(int u=1;u<=40;u++)if(score_active(t,u))active[u]=counts[u];
 bool tank=w.hero==20,has_kerrigan=false;for(int i=0;i<n;i++)has_kerrigan|=kerrigan_unit(units[i]);
 int race=c.template_id>0?field(t,c.template_id,RACE):c.race;race=min(race,3);int edition=(tank?4:0)+race;
 int compiled[41],compiled_count=0;for(int u=1;u<=40;u++)if(active[u]&&t.compiled_buffs[edition*41+u])compiled[compiled_count++]=u;
 float sac=slot?int(pos(e.w,"gv_献祭卡牌额外资源",slot)):0,hp=slot?pos(e.w,"gv_献祭生命值",slot):0,energy=slot?e.powered(slot):0;
 float raw=0,base=0,base_no_sac=0,nonbio=0,sun_weight=0,sun_total=0;
 for(int i=0;i<n;){int u=units[i],repeat=score_unit_run(units,n,i);float v=repeat*reward_value(t,scene,u);raw+=repeat*t.reward_values[u];float power=kerrigan_unit(u)?health_power(t,scene,slot,u,t.unit_values[u*4+2]+hp,v):v;
  base+=power;if(!(t.unit_flags[u]&(1<<2)))nonbio+=power;
  if(active[28]&&v>0){sun_total+=power;sun_weight+=power*sunshine_unit(e,scene,c,counts,u,hp,energy,has_kerrigan);}
 }base_no_sac=base;
 float scale=has_kerrigan?1.f:raw?1+sac/raw:1.f;if(!has_kerrigan){base=raw?base*scale:base+sac;nonbio=raw?nonbio*scale:nonbio;}
 float sun=sun_total?sun_weight/sun_total:0;int paired=tank?0:min(active[27],active[28]),independent=active[28]-paired;
 float sunshine=.25f*paired+independent*sun,proj=projection(c,scene),gold=.1f*(1+scene.golden)*active[6];
 unsigned kinds=addon_kinds(c);bool reactor=kinds&1,tech=kinds&2;
 int matches=(reactor?scene.reactors:0)+(tech?scene.tech:0)-(kinds==3?scene.dual_addons:0);
 int addon_stacks=score_active(t,14)?min(2,matches):0;
 float addon=.075f*addon_stacks;
 if(addon_stacks&&t.compiled_buffs[edition*41+14]){float weighted=0;for(int i=0;i<n;){int u=units[i],repeat=score_unit_run(units,n,i);float v=repeat*reward_value(t,scene,u);if(kerrigan_unit(u))v=health_power(t,scene,slot,u,t.unit_values[u*4+2]+hp,v);weighted+=v*coefficient(e,c,counts,race,14,u);}addon=base_no_sac?addon_stacks*weighted/base_no_sac:0;}
 float ordinary=0,triple=0,selected=0,legacy_ordinary=0;
 for(int u=1;u<=40;u++)if(active[u]){
  bool excluded=u==6||u==14||u==18||u==19||u==27||u==28||u==31||u==37||range_buff(u)||(u==1&&has_kerrigan);
  bool fixed=u==10||u==16||u==17||u==20||u==21||u==34||u==39;
  if(!excluded&&!fixed){if(u==4||u==8||u==9)triple+=active[u];else if(!(tank&&tank_negative(u)))ordinary+=active[u];}
  if(fixed){int count=t.upgrade_definitions[u*2+1]?1:active[u];selected+=u==20?.15f+.05f*(count-1):native_flat(u,tank)*count;}
  if(u!=6&&u!=14&&u!=18&&u!=28&&u!=31&&u!=34&&!range_buff(u)&&!(u==1&&has_kerrigan)&&!(tank&&tank_negative(u)))legacy_ordinary+=active[u];
 }
 if(tank)selected+=.2f*active[12]+.2f*active[13]+.25f*active[27];selected+=sunshine;if(active[4]&&active[31])selected+=.1f;
 float common=1+.1f*ordinary+.2f*triple+gold+.5f*proj+(counts[37]?.5f*proj:0)+scene.battlefield+addon+selected;
 float result=base*common-(active[10]?.075f*(t.upgrade_definitions[21]?1:active[10])*nonbio:0);
 float legacy=1+.1f*legacy_ordinary+gold+(tank?.2f*active[12]+.2f*active[13]+.25f*active[27]+sunshine:.1f*paired+independent*sun)+(active[34]?.05f:0);
 float flat=0,crystal=0,flat_no_sac=0,crystal_no_sac=0,hero_raw=0,hero_weighted=0,shield=0,poison=0;uint64_t applicable=0,positive_compiled=0;bool anti_air=false;
 int dark=min(max(c.custom[21],0),8);float ascension=0;
 float damage=1+.02f*dark+.1f*(1+scene.golden)*counts[6]+(counts[37]?proj:0);
 const int damage_ids[]={12,17,21,27,33,40};const float damage_values[]={.4f,.25f,.3f,.5f,.2f,.25f};
 for(int i=0;i<6;i++){int u=damage_ids[i];damage+=damage_values[i]*(t.upgrade_definitions[u*2+1]?min(1,counts[u]):counts[u]);}
 float tank_passive=0;if(tank){int count=0;for(int i=0;i<c.upgrade_count;i++)count+=!tank_negative(c.upgrades[i]);tank_passive=.15f*(count/2);}
 for(int i=0;i<n;){
  int u=units[i],repeat=score_unit_run(units,n,i),flags=t.unit_flags[u];float v=repeat*reward_value(t,scene,u),power=kerrigan_unit(u)?health_power(t,scene,slot,u,t.unit_values[u*4+2]+hp,v):v;
  float delta=0;for(int k=0;k<compiled_count;k++){int j=compiled[k];
   float coeff=coefficient(e,c,counts,race,j,u);uint64_t bit=uint64_t(1)<<j;
   if(v>0&&coeff>0&&((t.combat_masks[u]&bit)||(j==18&&(u==U_VoidRay||u==U_VoidRayShakuras||u==U_VoidRayTaldarim))))positive_compiled|=bit;
   if(j!=14&&j!=18&&j!=31){float old=native_flat(j,tank);if(j==10&&!(flags&(1<<2)))old=.075f;delta+=(t.upgrade_definitions[j*2+1]?1:active[j])*(coeff-old);}
  }
  float crystal_coefficient=active[18]?(t.upgrade_definitions[37]?1:active[18])*coefficient(e,c,counts,race,18,u):0;
  flat_no_sac+=power*delta;crystal_no_sac+=power*crystal_coefficient;
  if(v>0)applicable|=t.combat_masks[u];anti_air|=bool(t.score_units[u*8+5]);
  bool effective_ground=flags&(1<<9);
  float life=t.unit_values[u*4+2],shields=t.unit_values[u*4+3],durability=life+shields;
  // Direct damage/durability half weights; do not multiply poison or sunshine.
  ascension+=power*(.01f*dark*(int(bool((flags&(1<<11))||t.score_units[u*8+7]))+int(durability>0))+(dark==8&&(flags&(1<<11))?.1f:0.f));
  float hero=0;if(durability>0){if(w.hero==12||w.hero==13)hero=.2f;else if(w.hero==11&&effective_ground)hero=.0025f*w.hero_state[H_FORGE_POINTS]*(1+life/durability);}
  hero_raw+=v*hero;hero_weighted+=v*hero*(delta+crystal_coefficient);
  if(tank&&(flags&(1<<11)))result+=power*tank_passive;
  if(w.hero==36&&(flags&(1<<11))&&((flags&(1<<10))||t.score_units[u*8+6]||counts[5]))result+=power*.1f;
  float extra=100*scene.coverage*t.score_units[u*8+3]+(!(flags&(1<<7))&&counts[19]?5*energy:0);
  if(kerrigan_unit(u))durability+=hp;if(extra&&durability>0)shield+=.5f*power*log1pf(extra/durability);
  if(active[31]){float multiplier=damage;if(!(flags&(1<<11))&&counts[7])multiplier+=.2f;else if((flags&(1<<11))&&(flags&(1<<2))&&!tank)multiplier-=.1f*counts[22];if(w.hero==11&&effective_ground)multiplier+=.005f*w.hero_state[H_FORGE_POINTS];float hero_factor=w.hero==12||w.hero==13?1.2f:w.hero==18?1.15f:1.f;poison+=power*coefficient(e,c,counts,race,31,u)*fmaxf(0,multiplier)*hero_factor;}
 }
 flat=flat_no_sac*scale;crystal=crystal_no_sac*scale;poison*=scale;
 // Sacrifice can remain on a card containing only zero-value support units.
 // Native weighted coefficients use the default only when no override matches.
 if(!raw&&base){
  uint64_t membership=n?(uint64_t(1)<<2):0;for(int i=0;i<n;i++)membership|=t.buff_membership[edition*UNIT_COUNT+units[i]];
  for(int j=1;j<=40;j++)if(active[j]&&t.compiled_buffs[edition*41+j]&&j!=14&&j!=18&&j!=31){float value=(membership&(uint64_t(1)<<j))?0:coefficient(e,c,counts,race,j,0);flat+=base*(t.upgrade_definitions[j*2+1]?1:active[j])*(value-native_flat(j,tank));}
  if(active[18]&&!(membership&(uint64_t(1)<<18)))crystal=base*coefficient(e,c,counts,race,18,0)*(t.upgrade_definitions[37]?1:active[18]);
  if(active[31]&&!counts[7]&&(tank||!counts[22])&&w.hero!=11&&!t.score_parameters[7])poison=base*coefficient(e,c,counts,race,31,0)*damage*(w.hero==12||w.hero==13?1.2f:w.hero==18?1.15f:1.f);
 }
 result+=flat+crystal+shield+poison+ascension*scale;
 if(w.hero==18)result+=.15f*(base_no_sac*legacy+flat_no_sac+crystal_no_sac);
 else if(w.hero==11||w.hero==12||w.hero==13)result+=hero_raw*legacy+hero_weighted;
 uint64_t required=0;for(int u=1;u<=40;u++)if(active[u]&&u!=1)required|=uint64_t(1)<<u;
 for(int u=1;u<=40;u++)if(active[u]&&t.compiled_buffs[edition*41+u]){uint64_t bit=uint64_t(1)<<u;applicable=(applicable&~bit)|(positive_compiled&bit);}
 if((required&(uint64_t(1)<<4))&&(required&(uint64_t(1)<<31))&&(applicable&(uint64_t(1)<<4)))applicable|=(uint64_t(1)<<31)|(required&((uint64_t(1)<<17)|(uint64_t(1)<<21)|(uint64_t(1)<<27)|(uint64_t(1)<<33)|(uint64_t(1)<<40)));
 if(!(reactor||tech)||!addon)applicable&=~(uint64_t(1)<<14);if(!energy)applicable&=~(uint64_t(1)<<19);if(!(c.flags&PROJECTION))applicable&=~(uint64_t(1)<<37);if(!active[4]&&!anti_air)applicable&=~(uint64_t(1)<<34);
 int layers=0;for(int u=1;u<=40;u++)if((required&applicable)&(uint64_t(1)<<u)){int n=u==28?paired+(sun>0?independent:0):active[u];layers+=t.upgrade_definitions[u*2+1]?min(1,n):n;}
 const float bonuses[]={0,0,.02f,.04f,.08f,.16f,.32f};return result*(1+bonuses[min(6,layers)]);
}
struct ScoreArmy {
 const World& world;
 Card reinforcements{};
 __device__ ScoreArmy(const World& value):world(value){reinforcements.race=3;}
 __device__ bool present(int slot)const{
  return slot==8?((world.hero==39||world.hero==56)&&world.temporary_count):world.board[slot].present;
 }
 __device__ const Card& card(int slot)const{return slot==8?reinforcements:world.board[slot];}
 __device__ const uint16_t* units(int slot)const{return slot==8?world.temporary_units:world.board[slot].units;}
 __device__ int count(int slot)const{return slot==8?world.temporary_count:world.board[slot].unit_count;}
};
__device__ float Engine::score(float* parts)const{
 ScoreArmy army(w);
 ScoreScene scene{};scene.ground_coefficient=scene.hyperion=1;for(float& v:scene.crowd)v=1;
 float total=0,ground=0,support=0;bool reflected=false,raynor=false,leviathan=false,arbiter=false;int zeratul=0,hyperions=0;
 for(int s=1;s<=8;s++)if(army.present(s)){const auto& c=army.card(s);bool gravity=has_upgrade(c,34);reflected|=gravity&&has_upgrade(c,4);scene.golden+=live(c)&&golden(c);
  if(has_upgrade(c,14)){
   unsigned kinds=addon_kinds(c);scene.reactors+=bool(kinds&1);scene.tech+=bool(kinds&2);scene.dual_addons+=kinds==3;
  }
  const uint16_t* units=army.units(s);int n=army.count(s);
  for(int i=0;i<n;){int u=units[i],repeat=score_unit_run(units,n,i);hyperions+=repeat*(u==U_SJHyperion);zeratul+=repeat*(u==U_ZeratulVoidAiur01);raynor|=u==U_Raynor01;leviathan|=u==U_HotSLeviathan;arbiter|=u==U_ArbiterMP;
   if(s==8)continue;
   if(u==U_KerriganChar){if(!scene.queen_slot)scene.queen_slot=s;if(s==scene.queen_slot)scene.queen_count+=repeat;}
   if(u==U_Pylon||u==U_VoidPylon||u==U_Reactor||u==U_TechLab||u==U_TechReactor)continue;float value=repeat*economic(t,u);total+=value;if(t.score_units[u*8+4])ground+=value;if(gravity&&t.score_units[u*8+5])support+=value;
  }
 }
 float hyperion_full=t.score_parameters[8];if(hyperions>hyperion_full)scene.hyperion=(hyperion_full+.5f*(hyperions-hyperion_full))/hyperions;
 float g=reflected?1:total?fminf(1,support/(.3f*total)):0;scene.ground_coefficient=total?1-.3f*(ground/total)*(1-g):1;
 scene.battlefield=.08f*raynor+.08f*leviathan+.15f*arbiter;scene.coverage=zeratul?fminf(1,.25f+.25f*zeratul):0;int construct=aura(77);scene.projection_source=construct?(golden(w.board[construct])?2:1):0;
 float occupancy[22]={};
 for(int s=1;s<=8;s++){if(!army.present(s))continue;const Card& c=army.card(s);
  int counts[41]={};for(int i=0;i<c.upgrade_count;i++)counts[c.upgrades[i]]++;if(s!=8)hero_combat_counts(w,counts);if(counts[5]&&score_active(t,5))continue;
  const uint16_t* units=army.units(s);int n=army.count(s);
  float size=powf(1.15f,2*(score_active(t,13)?counts[13]:0))*powf(.85f,2*(score_active(t,36)?counts[36]:0));
  for(int i=0;i<n;){int u=units[i],repeat=score_unit_run(units,n,i),index=t.crowd_index[u];if(index){float base=t.score_units[u*8+1];occupancy[index-1]+=repeat*t.score_units[u*8+2]*size*base/(base+extra_range(*this,c,counts,u));}}
 }
 int order[22],n=t.score_parameters[6];for(int i=0;i<n;i++)order[i]=i;
 for(int i=1;i<n;i++){int id=order[i],j=i;float value=reward_value(t,scene,t.crowd_ids[id]);while(j&&reward_value(t,scene,t.crowd_ids[order[j-1]])<value){order[j]=order[j-1];j--;}order[j]=id;}
 float position=0;for(int i=0;i<n;){int end=i+1;float value=t.reward_values[t.crowd_ids[order[i]]]*(t.score_units[t.crowd_ids[order[i]]*8+4]?scene.ground_coefficient:1),amount=occupancy[order[i]];
  while(end<n){int u=t.crowd_ids[order[end]];float other=t.reward_values[u]*(t.score_units[u*8+4]?scene.ground_coefficient:1);if(other!=value)break;amount+=occupancy[order[end++]];}
  float kept=amount?(crowd_integral(position+amount)-crowd_integral(position))/amount:1;for(int j=i;j<end;j++)scene.crowd[order[j]+1]=kept;position+=amount;i=end;
 }
 float result=0;for(int s=1;s<=8;s++){float value=army.present(s)?card_score(*this,scene,army.card(s),s==8?0:s,army.units(s),army.count(s)):0;result+=value;if(parts)parts[s-1]=value;}
 return result;
}
__device__ float Engine::reward_score(const float* parts)const{
 float values[8];if(!parts){score(values);parts=values;}
 float result=0;
 for(int s=1;s<=7;s++)if(w.board[s].present){const auto& c=w.board[s];
  int index=c.template_id>0?c.template_id:TEMPLATE_COUNT+c.race;
  result+=parts[s-1]*t.card_reward_factors[index];
 }
 return result+parts[7]; // Temporary reinforcements have no owning card, as in native scoring.
}
__device__ void Engine::measure_round(float* out)const{
 for(int i=0;i<56;i++)out[i]=0;
 out[0]=score(out+8);out[2]=w.player[P_TIER];
 for(int s=1;s<=7;s++)if(w.board[s].present){const Card& c=w.board[s];
  for(int i=0;i<c.unit_count;i++)out[1]+=economic(t,c.units[i]);
  out[1]+=int(pos(w,"gv_献祭卡牌额外资源",s));
  out[16+s-1]=c.template_id;out[24+s-1]=c.display_template;out[32+s-1]=c.behavior;
  out[40+s-1]=c.race;out[48+s-1]=1;
 }
 if((w.hero==39||w.hero==56)&&w.temporary_count){out[16+7]=-4;out[40+7]=3;out[48+7]=1;}
 StaticTables prices=t;prices.reward_values=race_values;float constant=Engine{w,prices}.score();
 float sum=0;for(int r=0;r<4;r++){prices.reward_values=race_values+(r+1)*UNIT_COUNT;float v=Engine{w,prices}.score()-constant;out[3+r]=fmaxf(0,v);sum+=v;}
 prices.reward_values=race_values+5*UNIT_COUNT;float other=Engine{w,prices}.score();
 // Nonlinear scoring can have no additive unit-race decomposition.
 out[7]=fabsf(out[3]+out[4]+out[5]+other-out[0])<=fmaxf(.01f,fabsf(out[0])*2e-5f);
}
}
