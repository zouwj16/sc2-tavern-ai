const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const src=fs.readFileSync('sc2shop/rl/dashboard_compare.js','utf8'),ctx=vm.createContext({atob});
vm.runInContext(src.slice(src.indexOf('const historyCache='),src.indexOf('const visibleTrajectories=')),ctx);
const fixture=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
const start=performance.now();
const first=ctx.mergeHistory(fixture.first,false);
const decodeMs=performance.now()-start;
const delta=ctx.mergeHistory(fixture.delta,false);
const plain=x=>JSON.parse(JSON.stringify(x));
assert.deepEqual(plain(first.trajectories),plain(delta.trajectories).map((t,i)=>({...t,reset:first.trajectories[i].reset})));
let checked=0;
for(let i=0;i<first.trajectories.length;i++){
 const original=fixture.source.trajectories[i],next=first.trajectories[i];
 assert.equal(next.metrics.length,original.metrics.length);
 const fields=['update','steps','training_hours','entropy','explained_variance','kl','clip_fraction','policy_loss','value_loss','samples_per_second','sampling_samples_per_second','optimizer_samples_per_second'];
 for(let j=0;j<next.metrics.length;j++)for(const key of fields)assert.equal(next.metrics[j][key],original.metrics[j][key]);
 assert.deepEqual(plain(next.metrics.at(-1)),original.metrics.at(-1));
 assert.equal(next.evaluations.length,original.evaluations.length);
 for(let j=0;j<next.evaluations.length;j++){
  const a=original.evaluations[j],b=next.evaluations[j];
  for(const key of ['update','steps','suite','suite_id','status','source_run'])assert.equal(a[key]??undefined,b[key]);
  for(const key of ['statistics','late_statistics','early_statistics','base_late_statistics','base_early_statistics','round10_tavern_statistics'])
   for(const k of ['mean','ci_low','ci_high','n']){assert.equal(a[key]?.[k]??undefined,b[key]?.[k]);checked++}
  for(const key of ['base_rounds','rounds','round_power_statistics'])for(const r of [10,15])
   for(const k of ['mean','ci_low','ci_high','n']){assert.equal(a[key]?.[r]?.[k]??undefined,b[key]?.[r]?.[k]);checked++}
 }
 for(const suite of ['quick','full']){
  const a=original.evaluations.filter(e=>e.status==='complete'&&e.suite===suite).at(-1);
  const b=next.evaluations.filter(e=>e.status==='complete'&&e.suite===suite).at(-1);
  if(a)for(const key of ['base_rounds','round_power_statistics'])for(let r=1;r<=15;r++)
   for(const k of ['mean','ci_low','ci_high','n']){assert.equal(a[key]?.[r]?.[k]??undefined,b[key]?.[r]?.[k]);checked++}
 }
}
console.log(JSON.stringify({passed:true,exact_statistics:checked,decode_ms:decodeMs}));
const packet=(reset,update,removed=[])=>({format:'chart-columns-v1',trajectories:[{name:'synthetic',cursor:String(update),reset,
 metrics:{columns:['update','steps','entropy'],values:[[update],[update*100],[.1234567890123]],count:1,removed},
 evaluations:{columns:[],values:[],count:0,removed:[]}}]});
ctx.mergeHistory(packet(true,1),false);
ctx.mergeHistory(packet(false,2),false);
assert.deepEqual(plain(ctx.mergeHistory(packet(false,3,['1']),false).trajectories[0].metrics).map(r=>r.update),[2,3]);
assert.deepEqual(plain(ctx.mergeHistory(packet(true,4),false).trajectories[0].metrics).map(r=>r.update),[4]);
vm.runInContext(src.slice(src.indexOf('function nearest('),src.indexOf('/* ---------- metric definitions')),ctx);
vm.runInContext(src.slice(src.indexOf('function hideFocus('),src.indexOf('function applyRunFocus(')),ctx);
const cross={setAttribute(){}},dots={innerHTML:''},tip={style:{}};
const chart={xmin:0,xmax:10,X:x=>x*10,Y:y=>100-y,tip,
 vis:['red','green','blue'].map(color=>({color,points:[{x:2,y:5},{x:8,y:9}]})),
 svg:{querySelector:s=>s==='.cross'?cross:dots}};
ctx.focusChart(chart,7,null);assert.equal((dots.innerHTML.match(/class="fp"/g)||[]).length,3);
assert.match(dots.innerHTML,/cx="80" cy="91"/);
ctx.hideFocus(chart);assert.equal(dots.innerHTML,'');
console.log('Incremental corrections/reset and hover markers passed');
