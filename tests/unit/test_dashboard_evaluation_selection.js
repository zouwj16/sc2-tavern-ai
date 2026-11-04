const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const source=fs.readFileSync('sc2shop/rl/dashboard_compare.js','utf8');
const settings={suite:'full'},context=vm.createContext({settings,isNum:v=>typeof v==='number'&&Number.isFinite(v)});
vm.runInContext(source.slice(source.indexOf('function evaluationSuite('),source.indexOf('const legacyPower=')),context);
const a={suite:'full',status:'complete',update:1,power_metrics_protocol:'legacy'},
 b={suite:'quick',status:'complete',update:2},
 failed={suite:'full',status:'failed',update:3},
 c={suite:'full',status:'complete',update:4,power_metrics_protocol:'raw-and-final-neutral-v1'};
context.trajectory={evaluations:[a,b,failed,c]};
const selected=suite=>Array.from(vm.runInContext(`completeEvals(trajectory,${JSON.stringify(suite)})`,context));
assert.deepEqual(selected('full'),[a,b,c]);
assert.deepEqual(selected('quick'),[a,b,c]);
assert.deepEqual(selected('unavailable'),[a,b,c]);
context.trajectory={evaluations:[{...b,update:1},a,b,failed,{suite:'final',status:'complete',update:9}]};
assert.deepEqual(selected('full'),[a,b]);
context.trajectory={evaluations:[b,failed]};
assert.deepEqual(selected('full'),[b]);
context.trajectory={evaluations:[failed]};
assert.deepEqual(selected('full'),[]);
context.trajectory={evaluations:[]};
assert.deepEqual(selected('quick'),[]);

let reads=0;
const count=2000;
context.trajectory={evaluations:Array.from({length:count},(_,update)=>({update,
 get suite(){reads++;return update%2?'quick':'full'},
 get status(){reads++;return 'complete'}}))};
assert.equal(selected('full').length,count);
assert.ok(reads<=6*count,`Selection rescanned history: ${reads} reads for ${count} rows`);
context.samples=[{y:100,n:2},{y:0,n:2}];
const average=vm.runInContext('windowMean(samples)',context);
assert.ok(Math.abs(average.y-100*20/(20+20-19/9))<1e-10);
assert.equal(average.n,4);
assert.equal(average.lo,null,'Do not invent confidence intervals for weighted windows');
console.log('Unified evaluation selection, deduplication, weighted windows and final-suite isolation verified.');
