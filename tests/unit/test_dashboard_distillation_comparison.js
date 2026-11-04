const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const source=fs.readFileSync('sc2shop/rl/dashboard_compare.js','utf8');
const settings={tab:'distillation',suite:'quick',axis:'steps'};
const state={runs:[],live:{},hidden:new Set(),trajectories:[]};
const node={innerHTML:'',classList:{toggle(){}}};
const context=vm.createContext({settings,state,isNum:v=>v!=null&&Number.isFinite(v),
 color:()=> '#123456',axisValue:r=>r.steps,activeHours:()=>null,
 esc:String,fmt:String,compact:String,fmtValue:String,statusLabel:()=> '历史运行',PHASES:{},$:()=>node,tickClocks(){}});
vm.runInContext(source.slice(source.indexOf('const runStarted='),source.indexOf('function runItem(')),context);
vm.runInContext(source.slice(source.indexOf('const visibleTrajectories='),source.indexOf('const legacyPower=')),context);
vm.runInContext(source.slice(source.indexOf('const DISTILLATION='),source.indexOf('function sharedXDomain(')),context);
vm.runInContext(source.slice(source.indexOf('const distillationData='),source.indexOf('function distillationParameters(')),context);
vm.runInContext(source.slice(source.indexOf('function renderDistillation('),source.indexOf('/* ---------- table ---------- */')),context);
state.runs=[{name:'new',kind:'distill',started:200,modified:201},
 {name:'old',kind:'distill',started:100,modified:999},
 {name:'legacy',kind:'distill',started:50},{name:'rl',kind:'ppo',started:300}];
assert.deepEqual(Array.from(vm.runInContext('newestRuns(state.runs)',context),r=>r.name),['rl','new','old','legacy']);
state.trajectories=state.runs.map((r,i)=>({name:r.name,status:{phase:'completed',update:i},metrics:[{
 update:i,steps:i*10,supervised_loss:.4-i*.01}],evaluations:[{suite:'full',status:'complete',update:i,steps:i*10,
 distillation_retention:r.name==='legacy'?{natural_objective:.98,natural_final:.97}:{objective:.94,final_power:.92}}]}));
assert.deepEqual(Array.from(vm.runInContext('visibleTrajectories()',context),r=>r.name),['new','old','legacy']);
const curves=vm.runInContext("seriesFor(chartSpecs().find(s=>s.key==='distill-j'))",context);
assert.equal(curves.length,3,'All selected distillations share each chart, including historical runs without rich metadata');
assert.equal(curves[2].points[0].y,98,'Old natural evaluation fields retain their recorded ratio');
vm.runInContext('renderDistillation()',context);
assert.equal((node.innerHTML.match(/<article/g)||[]).length,1,'Only one compact status block');
assert.equal((node.innerHTML.match(/class="distillation-row"/g)||[]).length,3);
assert.ok(!node.innerHTML.includes('<details'));
assert.ok(!node.innerHTML.includes('distillation-stats'));
state.trajectories[0].teacher_baseline_reference={cases:2816,per_hero:64};
state.trajectories[0].evaluations[0].reference_retention={objective:.96,final_power:.95};
assert.equal(vm.runInContext("seriesFor(chartSpecs().find(s=>s.key==='distill-j'))[0].points[0].y",context),96);
state.trajectories[0].metrics[0].held_top1=.78;
assert.equal(vm.runInContext("seriesFor(chartSpecs().find(s=>s.key==='distill-validation-top1'))[0].points[0].y",context),78);
vm.runInContext('renderDistillation()',context);
assert.ok(!node.innerHTML.includes('<table'));
assert.ok(!node.innerHTML.includes('2816'),'Reference details do not occupy the overview');
assert.ok(vm.runInContext('distillationSummary(state.trajectories[0],{},true)',context).includes('2816'));
state.trajectories[0].evaluations.push({suite:'full',status:'complete',update:40960,steps:100000,
 distillation_retention:{objective:.8875,final_power:.8793}});
context.settings.evaluationView='rolling';
vm.runInContext(source.slice(source.indexOf('function windowMean('),source.indexOf('function smooth(')),context);
const rolling=vm.runInContext("seriesFor(chartSpecs().find(s=>s.key==='distill-j'))[0].points.at(-1).y",context);
assert.notEqual(rolling,88.75);
assert.ok(vm.runInContext('distillationSummary(state.trajectories[0],{})',context).includes(String(rolling)+'%'));
context.settings.evaluationView='recent';
assert.equal(vm.runInContext("seriesFor(chartSpecs().find(s=>s.key==='distill-j'))[0].points.at(-1).y",context),88.75);
assert.ok(vm.runInContext('distillationSummary(state.trajectories[0],{})',context).includes('88.75%'));
console.log('Chronological selection, historical distillation comparison and one compact block verified.');
assert.ok(vm.runInContext('distillationSummary(state.trajectories[0],{phase:"completed",fixed_budget_completed:true,completed_cycles:512,ratios:{objective:.971,final_power:.965}})',context).includes('独立最终评估'));
assert.ok(!vm.runInContext('distillationSummary(state.trajectories[0],{phase:"completed",fixed_budget_completed:false,ratios:{objective:.971,final_power:.965}})',context).includes('独立最终评估'));
