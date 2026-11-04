const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const source=fs.readFileSync('sc2shop/rl/dashboard_compare.js','utf8');
const container={classList:{toggle:(name,hidden)=>container.hidden=hidden},innerHTML:''};
const runs=[{name:'P',label:'P <训练>',metrics:[{learning_rate:1e-4,entropy_coefficient:.08}],
 status:{training_parameters:{learning_rate:9e-5,entropy_coefficient:.07}},config:{lr:.9}},
 {name:'T',metrics:[],status:{},config:{lr:.9,entropy:.9}},
 {name:'student',metrics:[],distillation:true}];
const context=vm.createContext({document:{getElementById:()=>container},settings:{tab:'training'},
 state:{live:{P:{training_parameters:{learning_rate:8.55e-5,entropy_coefficient:0,clip_epsilon:.2,value_coefficient:.5}}}},
 visibleTrajectories:()=>runs,isDistillation:t=>t.distillation,color:()=> '#123456'});
vm.runInContext(source.slice(source.indexOf('const $='),source.indexOf('function compact(')),context);
vm.runInContext(source.slice(source.indexOf('const TRAINING='),source.indexOf('const CALIBER_TAG=')),context);
vm.runInContext(source.slice(source.indexOf('const DISTILLATION='),source.indexOf('function seriesFor(')),context);
assert.deepEqual(Array.from(context.chartSpecs().slice(0,2),s=>s.field),['learning_rate','entropy_coefficient']);
let values=context.trainingParameters(runs[0]);
assert.equal(values[0][1],8.55e-5,'Applied live receipt beats saved config and completed metrics');
assert.equal(values[1][1],0,'A disabled entropy bonus is a real zero');
delete context.state.live.P;
assert.equal(context.trainingParameters(runs[0])[0][1],9e-5,'History response also carries applied parameters');
runs[0].status={};
assert.equal(context.trainingParameters(runs[0])[0][1],1e-4,'Old runs fall back to the latest actual update');
context.renderTrainingParameters();
assert.equal(container.hidden,false);
assert.match(container.innerHTML,/P &lt;训练&gt;/);
assert.match(container.innerHTML,/1\.00e-4/);
assert.ok(!container.innerHTML.includes('0.9'),'Never label initial config as current');
assert.equal((container.innerHTML.match(/training-parameter-row/g)||[]).length,2,'Distillation has its own panel');
assert.match(container.innerHTML,/熵系数 <b class="num">—/,'Missing historical parameters stay unknown');
context.settings.tab='performance';context.renderTrainingParameters();
assert.equal(container.hidden,true);
console.log('Training parameter charts and live values passed');
