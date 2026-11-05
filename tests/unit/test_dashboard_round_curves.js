const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const source=fs.readFileSync('sc2shop/rl/dashboard_compare.js','utf8');
const settings={tab:'performance',suite:'full',axis:'steps',smoothing:.9,evaluationView:'recent'};
const state={trajectories:[],hidden:new Set(),zoom:[200,300]};
const context=vm.createContext({settings,state,isNum:v=>v!=null&&Number.isFinite(v),axisValue:r=>r.update,color:()=> '#123456',legacyPower:()=>false});
vm.runInContext(source.slice(source.indexOf('const visibleTrajectories='),source.indexOf('const legacyPower=')),context);
vm.runInContext(source.slice(source.indexOf('function seriesFor('),source.indexOf('function sharedXDomain(')),context);
const rounds=value=>Object.fromEntries(Array.from({length:15},(_,i)=>[i+1,{mean:value+i,n:45}]));
state.trajectories=[{name:'trial',label:'trial',metrics:[],evaluations:[
 {suite:'full',status:'complete',update:1,base_rounds:rounds(10)},
 {suite:'full',status:'complete',update:2,base_rounds:rounds(100)},
 {suite:'quick',status:'complete',update:3,base_rounds:rounds(300)},
 {suite:'full',status:'failed',update:4}]}];
const series=()=>vm.runInContext("seriesFor({curve:'base_rounds'})",context);
assert.equal(series().length,1);assert.equal(series()[0].points.length,15);
assert.deepEqual(Array.from(series()[0].points,p=>p.x),Array.from({length:15},(_,i)=>i+1));
assert.equal(series()[0].points[0].y,300);assert.equal(series()[0].points[14].update,3);
settings.suite='quick';assert.equal(series()[0].points[0].y,300);
settings.suite='full';state.trajectories[0].evaluations.push({suite:'full',status:'complete',update:5});
assert.equal(series()[0].points[0].y,300,'An evaluation without this measurement does not erase the last measured curve');
console.log('Round curves preserve latest measured evaluation, 15 rounds, independent round axis, and missing-data gaps.');

state.trajectories[0].evaluations.push({suite:'full',status:'complete',update:6,base_rounds:{...rounds(100),16:{mean:999,n:64}}});
for(const view of ['recent','rolling']){
 settings.evaluationView=view;
 const last=series()[0].points.at(-1);
 assert.equal(last.x,16);assert.equal(last.y,999);
}
