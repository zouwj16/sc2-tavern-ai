const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const source=fs.readFileSync('sc2shop/rl/dashboard_compare.js','utf8');
const ctx=vm.createContext({Date,state:{live:{},serverOffset:0},isNum:v=>v!=null&&Number.isFinite(Number(v)),
  fmt:(v,d=1)=>v==null?'—':Number(v).toLocaleString('zh-CN',{maximumFractionDigits:d}),
  duration:()=>'',ago:()=>'',compact:String,color:()=>'',esc:String,PHASES:{evaluating:'评估中'},
  SUITES:{full:'完整评估'},modificationsCard:()=>''});
vm.runInContext(source.slice(source.indexOf('function liveCard('),source.indexOf('function renderLive(')),ctx);
const run={name:'student',label:'统一学生',metrics:[],evaluations:[],config:{direct_race_power:true,display_only:true},
  status:{phase:'evaluating',heartbeat:Date.now()/1000,controller:{coefficients:[1,1,1],ema:[.4,.3,.3],target:[1/3,1/3,1/3]},
  unified_quality:{update:20,handoff:[1,.92,.93],autonomous:[.98,.8,null]}}};
const html=ctx.liveCard(run);
assert.match(html,/目标 33\.3 \/ 33\.3 \/ 33\.3/);
assert.match(html,/自主保留/);assert.match(html,/T —/);assert.match(html,/评估中/);
delete run.status.controller.target;
assert.match(ctx.liveCard(run),/目标 50 \/ 25 \/ 25/);
console.log('Live controller target and measured quality display passed');
