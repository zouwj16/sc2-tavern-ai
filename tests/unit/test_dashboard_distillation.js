const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const source=fs.readFileSync('sc2shop/rl/dashboard_compare.js','utf8');
const context=vm.createContext({settings:{tab:'distillation'},isNum:v=>v!=null&&Number.isFinite(v)});
context.visibleTrajectories=()=>[{metrics:[{supervised_loss:.3,learning_rate:.0001,learning_seconds:.6}],evaluations:[]}];
context.completeEvals=t=>t.evaluations;
vm.runInContext(source.slice(source.indexOf('const DISTILLATION='),source.indexOf('function seriesFor(')),context);
const specs=vm.runInContext('chartSpecs()',context);
assert.equal(specs.length,3,'Only recorded metrics get chart cards');
assert.ok(!specs.some(s=>s.key==='distill-legacy-ce'));
assert.equal(specs[0].field,'supervised_loss');
const all=vm.runInContext('DISTILLATION',context);
const objective=all.find(s=>s.key==='distill-j'),finalPower=all.find(s=>s.key==='distill-final');
assert.equal(objective.value({}),null,'Missing retention must not become zero');
assert.equal(objective.value({distillation_retention:{objective:.985}}),98.5);
assert.equal(finalPower.value({distillation_retention:{final_power:.982}}),98.2);
assert.ok(!specs.some(s=>['value_loss','clip_fraction','entropy'].includes(s.field)));
assert.ok(source.includes("if(s.distillation)return distillationLiveCard(t,s)"));
// A remembered quick selection must not hide the periodic full retention suite.
context.settings.suite='quick';
context.visibleTrajectories=()=>[context.trajectory];
context.color=()=> '#123456';
context.axisValue=row=>row.steps;
context.activeHours=()=>null;
context.trajectory={name:'student',metrics:[],evaluations:[
 {suite:'quick',status:'complete',update:0,steps:0},
 {suite:'full',status:'complete',update:1,steps:1536},
 {suite:'full',status:'complete',update:2,steps:3072,distillation_retention:{objective:.94,final_power:.92}},
 {suite:'full',status:'failed',update:3,steps:4608,distillation_retention:{objective:1,final_power:1}},
 {suite:'held-out-final',status:'complete',update:4,steps:6144,distillation_retention:{objective:.99,final_power:.98}}
]};
vm.runInContext(source.slice(source.indexOf('function evaluationSuite('),source.indexOf('const legacyPower=')),context);
vm.runInContext(source.slice(source.indexOf('function seriesFor('),source.indexOf('function sharedXDomain(')),context);
for(const suite of ['quick','full']){
 context.settings.suite=suite;
 for(const [key,expected] of [['distill-j',94],['distill-final',92]]){
  const points=vm.runInContext(`seriesFor(chartSpecs().find(s=>s.key==='${key}'))[0].points`,context);
  assert.equal(points.length,1);
  assert.equal(points[0].y,expected);
  assert.equal(points[0].update,2);
 }
}
vm.runInContext('var state={live:{}}',context);
vm.runInContext(source.slice(source.indexOf('function acceptLiveStatus('),source.indexOf('function liveCard(')),context);
const accept=context.acceptLiveStatus;
const enriched={training_kind:'supervised-distillation',heartbeat:100,update:42000,distillation:{parameters:571072}};
accept('student',enriched);
for(let i=101;i<120;i++){
 accept('student',{training_kind:'supervised-distillation',heartbeat:i,update:42000+i,phase:'distributed-optimizing'});
 assert.equal(vm.runInContext('state.live.student.distillation.parameters',context),571072);
}
accept('student',{...enriched,heartbeat:110});
assert.equal(vm.runInContext('state.live.student.heartbeat',context),119,'Delayed chart response must not rewind live status');
accept('student',{...enriched,heartbeat:120,distillation:{parameters:571072,teacher_episodes:21120}});
assert.equal(vm.runInContext('state.live.student.distillation.teacher_episodes',context),21120);
accept('student',{heartbeat:121,phase:'sampling'});
assert.equal(vm.runInContext('state.live.student.distillation',context),undefined,'Unrelated new training must not retain distillation metadata');
console.log('Distillation charts keep exact retention, missing values and supervised metrics.');
