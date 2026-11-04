const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const source=fs.readFileSync('sc2shop/rl/dashboard_compare.js','utf8');
const saved={};
const ctx=vm.createContext({MAX_SELECTED:2,state:{runs:[],selected:new Set(),hidden:new Set()},
  store:{get:(k,d)=>k in saved?JSON.parse(saved[k]):d,set:(k,v)=>{saved[k]=JSON.stringify(v)}}});
vm.runInContext(source.slice(source.indexOf('const findRun='),source.indexOf('function continuationSelection(')),ctx);
vm.runInContext(source.slice(source.indexOf('function adoptNewRuns('),source.indexOf('function defaultSelection(')),ctx);
const state=ctx.state;
// First visit: everything already listed counts as seen, nothing is forced in.
state.runs=[{name:'old',active:true,members:['old']},{name:'done',active:false,members:['done']}];
state.selected=new Set(['done']);
assert.equal(ctx.adoptNewRuns(),false);
assert.deepEqual([...state.selected],['done']);
// A run started later is selected without touching the link.
state.runs.push({name:'hero-liberator-specialist-20261020',active:true,members:['hero-liberator-specialist-20261020']});
assert.equal(ctx.adoptNewRuns(),true);
assert.deepEqual([...state.selected],['done','hero-liberator-specialist-20261020']);
// When full, an idle selection makes room; a continuation of a seen run is not new.
state.runs.push({name:'race-t-finetune-20261020',active:true,members:['race-t-finetune-20261020']},
                {name:'old-2',active:true,members:['old','old-2']});
ctx.adoptNewRuns();
assert.deepEqual([...state.selected].sort(),['hero-liberator-specialist-20261020','race-t-finetune-20261020']);
assert.equal(ctx.adoptNewRuns(),false);
console.log('New active runs join the selection automatically');
