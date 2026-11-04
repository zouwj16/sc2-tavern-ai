const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const source=fs.readFileSync('sc2shop/rl/dashboard_compare.js','utf8');
const container={innerHTML:''};
const state={hardware:{cpu_percent:37,cpu_count:128,gpus:Array.from({length:8},(_,i)=>({
 index:i,name:'RTX <5090>',percent:i===7?null:i*10,used_mb:1024,total_mb:32768,temperature:42}))}};
const context=vm.createContext({document:{getElementById:()=>container},state});
vm.runInContext(source.slice(source.indexOf('const $='),source.indexOf('function compact(')),context);
vm.runInContext(source.slice(source.indexOf('function renderHardware('),source.indexOf('function renderConn(')),context);
context.renderHardware();
assert.match(container.innerHTML,/CPU 整机/);
assert.match(container.innerHTML,/37%/);
for(let i=0;i<8;i++)assert.match(container.innerHTML,new RegExp('GPU '+i+'<b'));
assert.match(container.innerHTML,/GPU 7<b class="num">—/);
assert.match(container.innerHTML,/显存 1 \/ 32 GB/);
assert.match(container.innerHTML,/RTX &lt;5090&gt;/);
assert.equal((container.innerHTML.match(/hw-chip/g)||[]).length,9);
state.hardware={gpus:[],cpu_percent:null};context.renderHardware();
assert.match(container.innerHTML,/CPU 整机<b class="num">—/);
assert.match(container.innerHTML,/未读取到GPU数据/);
// Resource polling remains active even when no training is selected.
Object.assign(context,{fetch:async()=>({ok:true,json:async()=>({now:123,runs:[],hardware:{cpu_percent:71,gpus:[]}})}),
 acceptLiveStatus:()=>{},renderLive:()=>{},renderDistillation:()=>{},renderConn:()=>{}});
state.trajectories=[];
vm.runInContext(source.slice(source.indexOf('async function pollLive('),source.indexOf('async function setView(')),context);
(async()=>{await context.pollLive();assert.equal(state.hardware.cpu_percent,71);assert.match(container.innerHTML,/71%/);
 console.log('All GPUs, system CPU, unknown telemetry and polling without selected runs passed');
})().catch(error=>{console.error(error);process.exitCode=1});
