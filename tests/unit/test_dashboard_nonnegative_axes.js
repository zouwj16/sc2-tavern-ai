const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const source=fs.readFileSync('sc2shop/rl/dashboard_compare.js','utf8');
const ctx=vm.createContext({settings:{axis:'training_hours',smoothing:0},state:{trajectories:[],focusRun:null},
 segments:p=>[p],bindChart:()=>{}});
vm.runInContext(source.slice(source.indexOf('const $='),source.indexOf('const ICON=')),ctx);
vm.runInContext(source.slice(source.indexOf('const TRAINING='),source.indexOf('const CALIBER_TAG=')),ctx);
vm.runInContext(source.slice(source.indexOf('const DISTILLATION='),source.indexOf('function availableDistillationCharts(')),ctx);
vm.runInContext(source.slice(source.indexOf('function draw(chart)'),source.indexOf('function bindChart(')),ctx);
const specs=vm.runInContext('[...TRAINING,...DISTILLATION]',ctx);
function draw(key,lo,hi,height=300){
 const spec=specs.find(s=>s.key===key);assert.ok(spec,key);
 const plot={clientWidth:500,clientHeight:height,innerHTML:'',querySelector:()=>({})};
 const chart={spec,plot,xd:[0,1],yd:[lo,hi],series:[{name:'trial',color:'#123',points:[{x:0,y:hi},{x:1,y:lo}]}]};
 ctx.draw(chart);assert.ok(chart.ready);assert.ok(Number.isFinite(chart.Y(lo)));
 return Array.from(plot.innerHTML.matchAll(/text-anchor="end">([^<]+)<\/text>/g),m=>m[1]);
}
// Reproduce screenshot: positive LR data previously rounded to a -0.0001 tick.
for(const key of ['learning-rate','distill-lr'])for(const height of [300,500]){
 const labels=draw(key,1.07e-5,2e-4,height);
 assert.ok(labels.includes('0'),labels);assert.ok(labels.every(x=>!x.startsWith('-')),labels);
}
for(const spec of specs.filter(s=>s.floor0)){
 assert.ok(draw(spec.key,0,1).every(x=>!x.startsWith('-')),spec.key);
 assert.ok(draw(spec.key,0,0).every(x=>!x.startsWith('-')),spec.key+' zero');
}
for(const key of ['ev','preupdate-ev','policy-loss','distill-j']){
 const spec=specs.find(s=>s.key===key);assert.ok(!spec.floor0,key);
 assert.ok(draw(key,-.5,.5).some(x=>x.startsWith('-')),key);
}
// Unexpected negative observations remain visible, even for declared positive metrics.
assert.ok(draw('kl',-.01,.02).some(x=>x.startsWith('-')));
console.log('Nonnegative chart axes, zero/constant values, signed metrics and negative observations passed');
