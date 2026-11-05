/* Read-only training monitor: complete shared-axis trajectories. No training control endpoints. */
'use strict';
const $=id=>document.getElementById(id);
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const isNum=v=>v!=null&&v!==''&&Number.isFinite(Number(v));
const fmt=(v,d=1)=>isNum(v)?Number(v).toLocaleString('zh-CN',{maximumFractionDigits:d}):'—';
const fmtValue=v=>!isNum(v)?'—':Math.abs(v)>0&&Math.abs(v)<.001?Number(v).toExponential(2):Math.abs(v)>=1000?fmt(v,0):Math.abs(v)>=10?fmt(v,1):fmt(v,3);
function compact(v,d=2){if(!isNum(v))return '—';const a=Math.abs(v);return a>=1e9?fmt(v/1e9,d)+'B':a>=1e6?fmt(v/1e6,d)+'M':a>=1e4?fmt(v/1e3,1)+'k':fmt(v,0)}
function duration(sec){if(!isNum(sec))return '—';sec=Math.max(0,Math.floor(sec));const h=Math.floor(sec/3600),m=Math.floor(sec%3600/60),s=sec%60,p=n=>String(n).padStart(2,'0');return h?`${h}:${p(m)}:${p(s)}`:`${m}:${p(s)}`}
function ago(sec){return sec<2?'刚刚':sec<60?Math.round(sec)+' 秒前':sec<3600?Math.round(sec/60)+' 分钟前':fmt(sec/3600,1)+' 小时前'}
function stepDecimals(step){const s=String(+Number(step).toPrecision(6));if(s.includes('e'))return 8;const i=s.indexOf('.');return i<0?0:Math.min(8,s.length-i-1)}
function axisLabel(v,step,kind){
 if(v===0)return '0';
 if(kind==='training_hours')return fmt(v,stepDecimals(step))+'h';
 const a=Math.max(Math.abs(v),Math.abs(step));
 if(a>=1e6)return fmt(v/1e6,stepDecimals(step/1e6))+'M';
 if(a>=1e4)return fmt(v/1e3,stepDecimals(step/1e3))+'k';
 return fmt(v,stepDecimals(step));
}
function niceTicks(lo,hi,count){
 const span=hi-lo||Math.abs(hi)||1,raw=span/Math.max(1,count),mag=10**Math.floor(Math.log10(raw)),n=raw/mag;
 const step=(n<=1?1:n<=2?2:n<=2.5?2.5:n<=5?5:10)*mag,ticks=[];
 for(let v=Math.floor(lo/step)*step;v<=Math.ceil(hi/step)*step+step*1e-9;v+=step)ticks.push(+v.toPrecision(12));
 return {ticks,step};
}

const ICON={
 sun:'<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>',
 moon:'<svg viewBox="0 0 24 24"><path d="M20 14.5A8 8 0 1 1 9.5 4a6.5 6.5 0 0 0 10.5 10.5z"/></svg>',
 auto:'<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="8"/><path d="M12 4a8 8 0 0 1 0 16z" fill="currentColor"/></svg>',
 pause:'<svg viewBox="0 0 24 24"><path d="M9 5v14M15 5v14"/></svg>',
 play:'<svg viewBox="0 0 24 24"><path d="M7 5l12 7-12 7z"/></svg>',
 expand:'<svg viewBox="0 0 24 24"><path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7"/></svg>',
 shrink:'<svg viewBox="0 0 24 24"><path d="M4 14h6v6M20 10h-6V4M14 10l7-7M3 21l7-7"/></svg>',
 chevron:'<svg viewBox="0 0 24 24"><path d="M6 9l6 6 6-6"/></svg>'};

const PHASES={initializing:'初始化',compiling:'首次编译 · 尚未开始计时',critic_warmup:'价值预热 · 策略冻结',sampling:'采样中',preparing_batches:'准备更新',optimizing:'优化中',auxiliary:'辅助学习中',saving:'保存检查点',update_complete:'训练中',evaluating:'评估中',waiting_for_evaluation:'最终评估',completed:'已完成',paused:'已暂停',failed:'失败',interrupted:'已中断',historical:'历史运行'};
const SUITES={full:'完整评估',quick:'历史评估'};
const EVAL_VIEWS={recent:'最近1点',rolling:'滑窗10点'};
const AXES={steps:'采样步数',update:'更新次数',training_hours:'累计训练用时'};
const ALGORITHMS=['v4-heroes16-player-bc-void-ban-20261015','v4-heroes16-bc-ban-ppg-20261015','v4-heroes16-bc-ban-pqn-20261015'];
// PPO red, PPG green, PQN blue are documented colors for the algorithm comparison.
const PINNED=[['v4-heroes16-player-bc-void-ban-',7],['v4-heroes16-bc-ban-ppg-',5],['v4-heroes16-bc-ban-pqn-',0]];
const SLOTS=8,MAX_SELECTED=8;

const store={get(k,d){try{const v=localStorage.getItem(k);return v==null?d:JSON.parse(v)}catch(e){return d}},set(k,v){try{localStorage.setItem(k,JSON.stringify(v))}catch(e){}}};
const DEFAULTS={tab:'performance',caliber:'base',suite:'full',evaluationView:'rolling',raceMode:'unit',axis:'training_hours',range:'all',smoothing:0,ci:false,collapsed:false,closed:[],wide:[],theme:'system'};
const settings={...DEFAULTS,...store.get('sc2-dash-settings-v3',{})};
if(!['2','3','4'].includes(settings.columns))settings.columns='4';
if(!settings.trainingTimeDefault){settings.axis='training_hours';settings.trainingTimeDefault=true;store.set('sc2-dash-settings-v3',settings);}
settings.suite='full';
if(!['recent','rolling'].includes(settings.evaluationView))settings.evaluationView='rolling';
if(!['unit','card'].includes(settings.raceMode))settings.raceMode='unit';
if(!['power','objective'].includes(settings.heroMetric))settings.heroMetric='power';
const requestedTab=new URLSearchParams(location.search).get('tab');
if(['performance','training','distillation','heroes','cards','units'].includes(requestedTab))settings.tab=requestedTab;
const requestedCaliber=new URLSearchParams(location.search).get('caliber');
if(['base','bonus','both'].includes(requestedCaliber))settings.caliber=requestedCaliber;
const saveSettings=()=>store.set('sc2-dash-settings-v3',settings);
const state={runs:[],selected:new Set(),hidden:new Set(),trajectories:[],live:{},serverOffset:0,hardware:{},
 stages:new URLSearchParams(location.search).get('view')==='stages',zoom:null,paused:false,busy:false,pending:false,liveBusy:false,
 initialized:false,showHistory:false,lastOk:0,error:null,sort:{key:null,dir:-1},colorMemory:store.get('sc2-dash-colors-v3',{}),slot:{},
 charts:[],chartSig:'',hover:null,customColors:store.get('sc2-dash-custom-colors-v1',{}),heroPortraits:null};

/* ---------- colors: follow the run, never its rank ---------- */
function assignColors(){
 const names=[...state.selected],slot={},used=new Set();
 for(const n of names){const pin=PINNED.find(([p])=>n.startsWith(p));if(pin&&!used.has(pin[1])){slot[n]=pin[1];used.add(pin[1])}}
 for(const n of names){if(n in slot)continue;const run=state.runs.find(r=>r.name===n);const inherited=[...(run?.ancestors||run?.members||[])].reverse().find(parent=>isNum(state.colorMemory[parent]));const s=state.colorMemory[n]??state.colorMemory[inherited];if(isNum(s)&&s<SLOTS&&!used.has(s)){slot[n]=s;used.add(s)}}
 for(const n of names){if(n in slot)continue;let s=0;while(used.has(s)&&s<SLOTS)s++;slot[n]=s%SLOTS;used.add(s)}
 for(const n of names){delete state.colorMemory[n];state.colorMemory[n]=slot[n]}
 const keys=Object.keys(state.colorMemory);for(const k of keys.slice(0,Math.max(0,keys.length-80)))delete state.colorMemory[k];
 store.set('sc2-dash-colors-v3',state.colorMemory);state.slot=slot;
}
const validColor=value=>typeof value==='string'&&/^#[0-9a-f]{6}$/i.test(value);
function customColor(name){
 const colors=state.customColors||{};
 if(validColor(colors[name]))return colors[name];
 const run=state.runs.find(r=>r.name===name);
 for(const parent of [...(run?.ancestors||run?.members||[])].reverse())if(validColor(colors[parent]))return colors[parent];
 return null;
}
const color=name=>customColor(name)||(state.slot[name]!=null?`var(--s${state.slot[name]+1})`:'var(--faint)');
function pickerColor(name){
 const chosen=customColor(name);if(chosen)return chosen;
 const slot=state.slot[name]??state.colorMemory[name];
 const value=getComputedStyle(document.documentElement).getPropertyValue(slot!=null?`--s${slot+1}`:'--faint').trim();
 return validColor(value)?value:'#2a78d6';
}
function setRunColor(name,value){
 if(!validColor(value)||!state.runs.some(r=>r.name===name))return;
 state.customColors={...state.customColors,[name]:value.toLowerCase()};
 store.set('sc2-dash-custom-colors-v1',state.customColors);
 for(const row of $('run-list').querySelectorAll('.run-item'))row.style.setProperty('--c',color(row.dataset.run));
 render();
}

/* ---------- selection & URL ---------- */
function remember(){
 store.set('sc2-training-selection-v2',[...state.selected]);
 const u=new URL(location);u.search='';u.searchParams.set('view',state.stages?'stages':'overall');
 u.searchParams.set('tab',settings.tab);
 if(state.selected.size)u.searchParams.set('runs',[...state.selected].join(','));history.replaceState(null,'',u);
}
const findRun=n=>state.runs.find(r=>r.name===n)||state.runs.find(r=>(r.members||[]).includes(n));
function continuationSelection(runs,selected,hidden){
 const next=new Set(),visible=new Set();
 for(const name of selected){
  const run=runs.find(r=>r.name===name)||runs.find(r=>(r.members||[]).includes(name));
  if(!run)continue;
  next.add(run.name);if(!hidden.has(name))visible.add(run.name);
 }
 return {selected:next,hidden:new Set([...next].filter(name=>!visible.has(name)))};
}
function statusLabel(t){return t.active?(PHASES[t.phase]||'训练中'):(PHASES[t.phase]==='训练中'?'已停止':PHASES[t.phase]||'历史运行')}
// Runs that start after the page last looked are selected automatically, so a
// new training appears without editing the link. Seen names persist per browser.
function adoptNewRuns(){
 const names=r=>[r.name,...(r.members||[])];
 const saved=store.get('sc2-training-seen-runs-v1',null);
 const seen=new Set(saved??state.runs.flatMap(names));
 const fresh=state.runs.filter(r=>r.active&&!names(r).some(n=>seen.has(n)));
 for(const run of fresh){
  if(state.selected.size>=MAX_SELECTED){
   const idle=[...state.selected].find(n=>!findRun(n)?.active);
   if(idle===undefined)break;
   state.selected.delete(idle);state.hidden.delete(idle);
  }
  state.selected.add(run.name);
 }
 store.set('sc2-training-seen-runs-v1',[...new Set([...seen,...state.runs.flatMap(names)])]);
 return fresh.length>0;
}
function defaultSelection(){const active=state.runs.filter(r=>r.active).map(r=>r.name);return active.length?active.slice(0,MAX_SELECTED):state.runs.filter(r=>r.official).slice(0,4).map(r=>r.name)}
async function loadRuns(){
 const response=await fetch('/api/runs?stages='+(state.stages?'1':'0'),{cache:'no-store'});
 if(!response.ok)throw Error('运行列表不可用');
 state.runs=await response.json();
 if(!state.initialized){
  const params=new URLSearchParams(location.search);
  let requested=(params.get('runs')||'').split(',').filter(Boolean);
  if(!requested.length){const legacy=params.get('run'),saved=store.get('sc2-training-selection-v2',[]);requested=legacy?[legacy]:saved.length?saved:defaultSelection()}
  if(state.stages&&requested.length===1&&!params.has('view')){const current=findRun(requested[0]);if(current?.ancestors?.length>1)requested=current.ancestors}
  state.selected=new Set();
  for(const name of requested){const item=findRun(name);if(item&&state.selected.size<MAX_SELECTED)state.selected.add(item.name)}
  adoptNewRuns();state.initialized=true;remember();
 }else{
  const before=[...state.selected].join(',');
  const next=continuationSelection(state.runs,state.selected,state.hidden);
  state.selected=next.selected;state.hidden=next.hidden;adoptNewRuns();
  if(before!==[...state.selected].join(',')){remember();state.zoom=null;poll(true)}
 }
 $('preset-algorithms').disabled=!ALGORITHMS.every(findRun);
 assignColors();renderSidebar();
}
function selectionChanged(){remember();assignColors();state.zoom=null;for(const n of [...state.hidden])if(!state.selected.has(n))state.hidden.delete(n);renderSidebar();poll(true)}
function selectOnly(names){state.selected=new Set(names.slice(0,MAX_SELECTED));selectionChanged()}

/* ---------- sidebar ---------- */
const runStarted=r=>{
 if(Number(r.started)>0)return Number(r.started);
 const date=r.name.match(/20\d{6}/)?.[0];
 return date?Date.UTC(+date.slice(0,4),+date.slice(4,6)-1,+date.slice(6,8))/1000:0;
};
const newestRuns=rows=>[...rows].sort((a,b)=>runStarted(b)-runStarted(a)||a.name.localeCompare(b.name));
const isDistillation=t=>t.kind==='distill'||state.runs.find(r=>r.name===t.name)?.kind==='distill'
 ||(state.live[t.name]||t.status||{}).training_kind==='supervised-distillation'
 ||t.metrics?.some(row=>row.training_kind==='supervised-distillation');
function runItem(r){
 const on=state.selected.has(r.name),stale=r.active&&false,members=(r.members||[]).length;
 const dot=r.active?'live-dot':(r.phase==='failed'?'live-dot stale':'live-dot idle');
 return `<div class="run-item ${on?'on':''}" data-run="${esc(r.name)}" style="--c:${color(r.name)}" title="${esc(r.name)}"><label class="run-select"><input type="checkbox" value="${esc(r.name)}" ${on?'checked':''}><span class="check"></span><span>
 <span class="run-label">${esc(r.label||r.name)}</span>
 <span class="run-meta" title="${esc(statusLabel(r))}${isNum(r.update)?' · 更新 '+fmt(r.update,0):''}${members>1?' · 续训 '+(members-1)+' 次':''}"><i class="${dot}${stale?' stale':''}"></i>${compact(r.steps)}</span></span></label><input class="run-color" type="color" value="${pickerColor(r.name)}" data-color-run="${esc(r.name)}" aria-label="${esc(r.label||r.name)}颜色" title="自选颜色"></div>`;
}
function renderSidebar(){
 if(document.activeElement?.matches('.run-color'))return;
 const q=$('search').value.trim().toLowerCase(),match=r=>!q||(r.name+' '+(r.label||'')).toLowerCase().includes(q);
 state.historyExpanded??=new Set();
 let html='';
 for(const [kind,title] of [['distill','蒸馏'],['eval','评估'],['rl','RL']]){
  const rows=newestRuns(state.runs.filter(r=>match(r)&&(r.kind==='eval'?'eval':isDistillation(r)?'distill':'rl')===kind));
  if(!rows.length)continue;
  const expanded=q||state.historyExpanded.has(kind),recent=new Set(rows.filter(r=>!r.active).slice(0,5).map(r=>r.name));
  const shown=rows.filter(r=>expanded||r.active||recent.has(r.name)||state.selected.has(r.name));
  html+=`<div class="group-head"><span>${title} · ${rows.length}</span>${!q&&rows.filter(r=>!r.active).length>5?`<button class="link" data-history-kind="${kind}">${expanded?'收起':'全部显示'}</button>`:''}</div>`+shown.map(runItem).join('');
 }
 const sidebarScroll=$('run-list').scrollTop;
 $('run-list').innerHTML=html||'<div class="empty-list">没有匹配的训练</div>';
 $('run-list').scrollTop=sidebarScroll;
 $('run-list').querySelectorAll('[data-history-kind]').forEach(node=>node.onclick=()=>{
  const kind=node.dataset.historyKind;state.historyExpanded.has(kind)?state.historyExpanded.delete(kind):state.historyExpanded.add(kind);renderSidebar();
 });
 $('run-list').querySelectorAll('input[type=checkbox]').forEach(node=>node.onchange=()=>{
  if(node.checked){if(state.selected.size>=MAX_SELECTED){node.checked=false;flashFoot(`最多同时比较 ${MAX_SELECTED} 条训练`);return}state.selected.add(node.value)}
  else state.selected.delete(node.value);
  selectionChanged();
 });
 $('run-list').querySelectorAll('.run-color').forEach(node=>{
  node.oninput=()=>setRunColor(node.dataset.colorRun,node.value);
  node.onchange=()=>setRunColor(node.dataset.colorRun,node.value);
  node.onblur=()=>renderSidebar();
 });
 renderSideFoot();
}
let footTimer=0;
function renderSideFoot(){if(footTimer)return;$('side-foot').textContent=`${state.selected.size} / ${MAX_SELECTED}`}
function flashFoot(text){clearTimeout(footTimer);$('side-foot').innerHTML=`<span style="color:var(--warn)">${esc(text)}</span>`;footTimer=setTimeout(()=>{footTimer=0;renderSideFoot()},2500)}

/* ---------- data helpers ---------- */
const historyCache=new Map();
function chartColumn(column,count,previous){
 const array=values=>{if(values.length!==count)throw Error('Invalid column length');return visit=>values.forEach(visit)};
 if(Array.isArray(column))return array(column);
 if(Number.isInteger(column?.ref)){
  if(column.ref<0||column.ref>=previous.length)throw Error('Invalid column reference');
  return previous[column.ref];
 }
 if(Object.hasOwn(column,'constant'))return visit=>{if(column.constant!=null)for(let i=0;i<count;i++)visit(column.constant,i)};
 if(Array.isArray(column.at)&&Array.isArray(column.values)){
  if(column.at.length!==column.values.length)throw Error('Invalid sparse column');
  let last=-1;for(const index of column.at){if(!Number.isInteger(index)||index<=last||index>=count)throw Error('Invalid sparse index');last=index}
  return visit=>column.at.forEach((index,i)=>visit(column.values[i],index));
 }
 if(Array.isArray(column.dictionary)&&Array.isArray(column.indices)){
  if(column.indices.length!==count||column.indices.some(i=>!Number.isInteger(i)||i<0||i>=column.dictionary.length))throw Error('Invalid dictionary column');
  return visit=>column.indices.forEach((index,i)=>visit(column.dictionary[index],i));
 }
 if(typeof column.f64==='string'){
  const bytes=atob(column.f64);if(bytes.length!==count*8)throw Error('Invalid numeric column');
  const buffer=new Uint8Array(bytes.length);
  for(let byte=0;byte<8;byte++)for(let i=0;i<count;i++)buffer[i*8+byte]=bytes.charCodeAt(byte*count+i);
  const view=new DataView(buffer.buffer);
  return visit=>{for(let i=0;i<count;i++){const value=view.getFloat64(i*8,true);if(!Number.isNaN(value))visit(value,i)}};
 }
 throw Error('Unsupported column encoding');
}
function decodeTable(table){
 const paths=table.columns.map(k=>k.split('.'));
 if(!Number.isSafeInteger(table.count)||table.count<0||paths.length!==table.values.length)throw Error('Invalid table');
 const rows=Array.from({length:table.count},()=>({})),decoded=[];
 table.values.forEach((column,i)=>{
  const path=paths[i];if(path.some(key=>['__proto__','constructor','prototype'].includes(key)))throw Error('Invalid column');
  const parents=path.slice(0,-1),key=path.at(-1),visit=chartColumn(column,table.count,decoded);decoded.push(visit);
  visit((value,index)=>{if(value==null)return;let target=rows[index];for(const key of parents)target=target[key]??=(Object.create(null));target[key]=value});
 });
 return rows;
}
function mergeHistory(next,stages){
 if(!['chart-columns-v1','chart-columns-v2'].includes(next.format))throw Error('不支持的历史数据格式');
 const trajectories=next.trajectories.map(t=>{
  const cacheKey=(stages?'stages:':'overall:')+t.name,prior=historyCache.get(cacheKey);
  if(!t.reset&&!prior)throw Error('历史缓存已失效，请重试');
  const result={...t};
  for(const kind of ['metrics','evaluations']){
   if(!t.reset&&t[kind].count===0&&!t[kind].removed.length){result[kind]=prior[kind];continue}
   const key=r=>kind==='metrics'?String(r.update):r.suite+':'+r.update;
   const records=new Map(t.reset?[]:prior[kind].map(r=>[key(r),r]));
   for(const id of t[kind].removed)records.delete(id);
   for(const row of decodeTable(t[kind]))records.set(key(row),row);
   result[kind]=[...records.values()].sort((a,b)=>(a.steps-b.steps)||(a.update-b.update));
  }
  historyCache.delete(cacheKey);historyCache.set(cacheKey,result);return result;
 });
 while(historyCache.size>16)historyCache.delete(historyCache.keys().next().value);
 return {...next,trajectories};
}
const visibleTrajectories=()=>state.trajectories.filter(t=>!state.hidden.has(t.name)&&(settings.tab!=='distillation'||isDistillation(t)));
// A scoring change annotates history; it must never hide completed records.
function evaluationSuite(t,requested=settings.suite){
 return 'full';
}
function completeEvals(t,suite=settings.suite){
 const points=new Map();
 for(const e of t.evaluations){
  if(e.status!=='complete'||!['full','quick'].includes(e.suite))continue;
  if(!points.has(e.update)||e.suite==='full')points.set(e.update,e);
 }
 return [...points.values()].sort((a,b)=>(a.steps-b.steps)||(a.update-b.update));
}
function windowMean(points){
 const valid=points.map((p,i)=>({p,w:20-19*i/9})).filter(({p})=>isNum(p?.y));
 const total=valid.reduce((s,{w})=>s+w,0);
 if(!total)return null;
 return {...valid[0].p,y:valid.reduce((s,{p,w})=>s+p.y*w,0)/total,
  lo:null,hi:null,n:valid.reduce((s,{p})=>s+(p.n||0),0),windowPoints:valid.length,
  legacy:valid.some(({p})=>p.legacy)};
}
const legacyPower=e=>e.power_metrics_protocol!=='raw-and-final-neutral-v1';
function activeHours(row,t){
 if(row.training_hours!=null)return row.training_hours;if(row.steps===0)return 0;
 const rows=t.metrics;if(!rows.length||row.steps<rows[0].steps)return null;
 let low=0,high=rows.length-1;while(low<high){const mid=Math.floor((low+high+1)/2);if(rows[mid].steps<=row.steps)low=mid;else high=mid-1}
 return rows[low]?.training_hours;
}
const axisValue=(row,t)=>settings.axis==='training_hours'?activeHours(row,t):row[settings.axis];
function segments(points){
 const gaps=points.slice(1).map((p,i)=>p.x-points[i].x).filter(x=>x>0).sort((a,b)=>a-b),threshold=gaps.length?3*gaps[Math.floor(gaps.length/2)]:Infinity;
 const groups=[];let group=[];for(const p of points){if(group.length&&p.x-group.at(-1).x>threshold){groups.push(group);group=[]}group.push(p)}if(group.length)groups.push(group);return groups;
}
function smooth(points,weight){let value=null;return points.map(p=>{value=value==null?p.y:weight*value+(1-weight)*p.y;return{...p,y:value}})}
function nearest(points,x){if(!points.length)return null;let low=0,high=points.length-1;while(low<high){const mid=Math.floor((low+high)/2);if(points[mid].x<x)low=mid+1;else high=mid}const a=points[low],b=points[Math.max(0,low-1)];return Math.abs(a.x-x)<Math.abs(b.x-x)?a:b}

/* ---------- metric definitions ---------- */
const S=key=>({value:e=>e[key]?.mean,ci:e=>[e[key]?.ci_low,e[key]?.ci_high],n:e=>e[key]?.n});
const R=(key,round)=>({value:e=>e[key]?.[round]?.mean,ci:e=>[e[key]?.[round]?.ci_low,e[key]?.[round]?.ci_high],n:e=>e[key]?.[round]?.n});
const PERFORMANCE=[
 {key:'curve',title:'回合战力曲线',sub:'同一评估时间线 · 最近1点或滑窗10点',curve:{base:'base_rounds',bonus:'round_power_statistics'},floor0:true},
 {key:'j',title:'综合得分 J',sub:'加权战力 − 低战力惩罚',single:S('net_objective_statistics')},
 {key:'early',title:'前 6 回合均值',sub:'第 1–6 回合，回合结束效果结算后',base:S('base_early_statistics'),bonus:S('early_statistics'),floor0:true},
 {key:'r10',title:'第 10 回合战力',sub:'回合结束效果结算后',base:R('base_rounds',10),bonus:R('rounds',10),floor0:true},
 {key:'r16',title:'第 16 回合战力',sub:'回合结束效果结算后',base:R('base_rounds',16),bonus:R('rounds',16),floor0:true},
 {key:'r15',title:'第 15 回合战力',sub:'回合结束效果结算后',base:R('base_rounds',15),bonus:R('rounds',15),floor0:true},
 {key:'tavern',title:'第 10 回合酒馆等级',sub:'第 10 回合结束时的平均等级',single:S('round10_tavern_statistics'),domain:[1,6]}];
const TRAINING=[
 {key:'learning-rate',title:'学习率',sub:'每次完成更新实际使用的学习率',field:'learning_rate',floor0:true},
 {key:'entropy-coefficient',title:'策略熵系数',sub:'每次完成更新实际使用的熵奖励权重',field:'entropy_coefficient',floor0:true},
 {key:'entropy',title:'策略熵',sub:'动作分布的探索程度',field:'entropy',floor0:true},
 {key:'ev',title:'价值解释方差',sub:'越接近 1，价值预测越准确',field:'explained_variance'},
 {key:'preupdate-ev',title:'新采样价值解释方差',sub:'本轮优化前的预测质量',field:'preupdate_explained_variance'},
 {key:'kl',title:'近似 KL',sub:'每次更新的策略变化',field:'kl',floor0:true},
 {key:'clip',title:'裁剪比例',sub:'策略比率被裁剪的样本比例',field:'clip_fraction',floor0:true},
 {key:'reference-kl',title:'与初始策略的 KL',sub:'固定初始策略与当前策略的分布差异',field:'reference_kl_loss',floor0:true},
 {key:'reference-coefficient',title:'初始策略约束系数',sub:'保留初始策略的约束强度',field:'reference_kl_coefficient',floor0:true},
 {key:'policy-loss',title:'策略损失',sub:'优化目标',field:'policy_loss'},
 {key:'value-loss',title:'价值损失',sub:'优化目标',field:'value_loss',floor0:true},
 {key:'throughput',title:'整体更新吞吐',sub:'完整更新的环境步数 / 秒，含采样与优化',field:'samples_per_second',floor0:true},
 {key:'sampling',title:'采样吞吐',sub:'采样阶段的环境步数 / 秒',field:'sampling_samples_per_second',floor0:true},
 {key:'optimizer',title:'优化吞吐',sub:'优化阶段样本 / 秒，含重复训练样本',field:'optimizer_samples_per_second',floor0:true}];
const TRAINING_PARAMETERS=[['learning_rate','学习率'],['entropy_coefficient','熵系数'],['clip_epsilon','PPO 裁剪阈值'],['value_coefficient','价值损失系数']];
function trainingParameters(t){
 const applied=(state.live[t.name]||t.status||{}).training_parameters||{},last=t.metrics.at(-1)||{};
 return TRAINING_PARAMETERS.map(([key,label])=>[label,applied[key]??last[key]]);
}
function renderTrainingParameters(){
 const container=$('training-parameters'),runs=settings.tab==='training'?visibleTrajectories().filter(t=>!isDistillation(t)):[];
 container.classList.toggle('hidden',!runs.length);
 container.innerHTML=runs.map(t=>`<div class="training-parameter-row"><span class="parameter-run"><i class="dot" style="background:${color(t.name)}"></i>${esc(t.label||t.name)}</span>${trainingParameters(t).map(([label,value])=>`<span>${label} <b class="num">${fmtValue(value)}</b></span>`).join('')}</div>`).join('');
}
const CALIBER_TAG={base:'原始战力',bonus:'最终战力'};
const DISTILLATION=[
 {key:'distill-loss',title:'监督总损失',sub:'t=0为更新前首轮样本目标；后续为训练总目标；不同监督配方不直接比较',field:'supervised_loss',floor0:true},
 {key:'distill-policy-kl',title:'采样策略 KL',sub:'t=0为更新前首轮样本；后续为学习后当前批次；不含价值项与错误加权',field:'sample_policy_kl',floor0:true},
 {key:'distill-fixed-kl',title:'固定样本策略 KL',sub:'本次启动首轮固定8192条；可能进入回放池，续训时重建，不是独立验证集',field:'fixed_policy_kl',floor0:true},
 {key:'distill-value-mse',title:'归一化价值误差',sub:'t=0为更新前首轮样本；后续为学习后当前批次；未乘价值损失系数',field:'sample_value_mse',floor0:true},
 {key:'distill-hard-ce',title:'硬标签交叉熵',sub:'t=0为更新前首轮样本；后续为学习后当前批次；未乘策略损失系数',field:'sample_hard_ce',floor0:true},
 {key:'distill-fresh-retained',title:'本轮新入历史池样本数',sub:'实际保留到历史蓄水池的新记录；不等于生成量',field:'newly_retained_rows',floor0:true},
 {key:'distill-validation-kl',title:'验证 KL',sub:'独立验证集',field:'held_kl',floor0:true},
 {key:'distill-validation-top1',title:'动作命中率（%）',sub:'独立验证集',field:'held_top1',scale:100,floor0:true},
 {key:'distill-j',title:'综合战力保留率（%）',sub:'完整开发评估 · 学生 / 对应老师基准 · 按任务设定的目标验收',suite:'full',variant:'single',value:e=>{const r=e.reference_retention||e.distillation_retention,v=r?.objective??r?.natural_objective;return isNum(v)?100*v:null}},
 {key:'distill-final',title:'终局战力保留率（%）',sub:'完整开发评估 · 第15回合全场最终战力 · 学生 / 各自老师基准',suite:'full',variant:'single',value:e=>{const r=e.reference_retention||e.distillation_retention,v=r?.final_power??r?.natural_final;return isNum(v)?100*v:null},floor0:true},
 {key:'distill-lr',title:'学习率',sub:'当前学习率',field:'learning_rate',floor0:true},
 {key:'distill-fresh-speed',title:'新增采样吞吐',sub:'每秒新增环境步，含采样、缓存和学习耗时',field:'samples_per_second',floor0:true},
 {key:'distill-unique',title:'每轮学习覆盖样本数',sub:'本轮实际参与学习的不同缓存记录数',field:'unique_training_rows',floor0:true},
 {key:'distill-speed',title:'优化样本使用吞吐',sub:'已完成优化阶段的样本使用次数 / 秒；不代表新增采样速度',field:'optimizer_samples_per_second',floor0:true},
 {key:'distill-sampling-time',title:'每轮采样耗时（秒）',sub:'老师示范或学生纠错采集',field:'sampling_seconds',floor0:true},
 {key:'distill-learning-time',title:'每轮学习耗时（秒）',sub:'含首次编译；后续点反映稳定学习速度',field:'learning_seconds',floor0:true},
 {key:'distill-history',title:'老师示范积累',sub:'已保存的老师示范样本数',field:'teacher_history_rows',floor0:true},
 {key:'distill-corrections',title:'学生纠错样本',sub:'当前纠错缓冲区样本数',field:'correction_rows',floor0:true}];
function availableDistillationCharts(){
 const runs=visibleTrajectories();
 return DISTILLATION.filter(m=>runs.some(t=>m.field?t.metrics.some(r=>isNum(r[m.field])):completeEvals(t,m.suite).some(e=>isNum(m.value(e)))));
}
function chartSpecs(){
 if(['heroes','cards','units'].includes(settings.tab))return [];
 if(settings.tab==='distillation')return availableDistillationCharts().map(m=>({...m,id:m.key}));
 if(settings.tab==='training')return TRAINING.map(m=>({...m,id:m.key}));
 const out=[],both=settings.caliber==='both';
 for(const m of PERFORMANCE){
  const variants=m.single?['single']:both?['base','bonus']:[settings.caliber];
  for(const v of variants){
   const spec={key:m.key,id:m.key+'-'+v,title:m.title,sub:m.sub,variant:v,tag:CALIBER_TAG[v],domain:m.domain,floor0:m.floor0,group:both?m.title:null,pair:both&&!m.single?m.key:null};
   if(m.curve)spec.curve=m.curve[v];else Object.assign(spec,m.single||m[v]);
   out.push(spec);
  }
 }
 return out;
}
function seriesFor(spec){
 return visibleTrajectories().map(t=>{
  let points;
  if(spec.curve){
   const window=completeEvals(t).filter(e=>e[spec.curve]).slice(settings.evaluationView==='recent'?-1:-10).reverse();
   const rounds=[...new Set(window.flatMap(e=>Object.keys(e[spec.curve]).map(Number)))].filter(r=>Number.isInteger(r)&&r>0).sort((a,b)=>a-b);
   points=rounds.map(r=>{
    const samples=window.map(e=>{const v=e[spec.curve]?.[r];return{x:r,y:v?.mean,lo:v?.ci_low,hi:v?.ci_high,steps:e.steps,update:e.update,n:v?.n,legacy:legacyPower(e)}});
    return settings.evaluationView==='recent'?samples[0]:windowMean(samples);
   }).filter(p=>p&&isNum(p.y));
  }else{
   const rows=spec.field?t.metrics:completeEvals(t,spec.suite||settings.suite);
   points=rows.map(row=>{const ci=spec.ci?.(row)||[];const value=spec.field?row[spec.field]:spec.value(row);return{x:axisValue(row,t),y:isNum(value)?value*(spec.scale??1):value,lo:ci[0],hi:ci[1],steps:row.steps,update:row.update,hours:activeHours(row,t),n:spec.n?.(row),legacy:!spec.field&&spec.variant!=='single'&&legacyPower(row)}});
   if(!spec.field&&settings.evaluationView==='rolling')points=points.map((p,i)=>({...windowMean(points.slice(Math.max(0,i-9),i+1).reverse()),x:p.x,update:p.update,steps:p.steps,hours:p.hours}));
   points=points.filter(p=>isNum(p.x)&&isNum(p.y));
  }
  return{name:t.name,label:t.label||t.name,color:color(t.name),points};
 });
}
function sharedXDomain(){
 if(state.zoom)return state.zoom;
 const ts=visibleTrajectories();let xmax=0;const ends=[];
 for(const t of ts){
  let end=-Infinity;
  for(const row of [t.metrics.at(-1),completeEvals(t).at(-1)].filter(Boolean)){const x=axisValue(row,t);if(isNum(x))end=Math.max(end,x)}
  if(isNum(end)){xmax=Math.max(xmax,end);const last=t.metrics.at(-1);const progress=last?axisValue(last,t):end;ends.push(isNum(progress)?progress:end)}
 }
 if(settings.range==='common'&&ends.length)xmax=Math.min(...ends);
 return [0,xmax||1];
}
function yExtent(series,[xmin,xmax],withCi){
 let lo=Infinity,hi=-Infinity;
 for(const s of series)for(const p of s.points){if(p.x<xmin||p.x>xmax)continue;lo=Math.min(lo,p.y);hi=Math.max(hi,p.y);if(withCi&&isNum(p.lo)&&isNum(p.hi)){lo=Math.min(lo,p.lo);hi=Math.max(hi,p.hi)}}
 return [lo,hi];
}

/* ---------- charts ---------- */
const resizeObserver=new ResizeObserver(entries=>{for(const entry of entries){const chart=state.charts.find(c=>c.plot===entry.target);if(chart&&!chart.queued){chart.queued=true;requestAnimationFrame(()=>{chart.queued=false;draw(chart);restoreHover()})}}});
function buildChartCards(specs){
 resizeObserver.disconnect();
 let html='',group=null;
 for(const spec of specs){
  if(spec.group&&spec.group!==group){group=spec.group;html+=`<div class="group-title">${esc(group)}</div>`}
  const wide=settings.wide.includes(spec.id);
  html+=`<article class="card chart-card${wide?' wide':''}" data-chart="${spec.id}"><div class="chart-head"><div><h3 title="${esc(spec.sub)}">${esc(spec.title)}${spec.tag&&settings.caliber==='both'?`<span class="tag ${spec.variant}">${spec.tag==='真实战力'?'真实':spec.tag}</span>`:''}</h3></div><div class="tools"><button class="icon-btn" data-expand="${spec.id}" title="${wide?'还原':'放大'}" aria-label="${wide?'还原':'放大'}">${wide?ICON.shrink:ICON.expand}</button></div></div><div class="latest"></div><div class="plot"></div></article>`;
 }
 $('charts').innerHTML=html;
 state.charts=specs.map(spec=>{const card=$('charts').querySelector(`[data-chart="${spec.id}"]`);return{spec,card,plot:card.querySelector('.plot')}});
 for(const chart of state.charts)resizeObserver.observe(chart.plot);
}
function renderCharts(){
 renderTrainingParameters();
 const specs=chartSpecs(),sig=specs.map(s=>s.id).join('|');
 $('charts').className='chart-grid'+(settings.tab==='performance'&&settings.caliber==='both'?' pairs':'');
 if(sig!==state.chartSig){state.chartSig=sig;buildChartCards(specs)}
 const xd=sharedXDomain(),ci=settings.ci&&settings.tab==='performance';
 for(const chart of state.charts){chart.series=seriesFor(chart.spec);chart.xd=chart.spec.curve?[1,Math.max(1,...chart.series.map(s=>s.points.at(-1)?.x||1))]:xd;chart.ci=ci&&!chart.spec.curve;chart.yd=yExtent(chart.series,chart.xd,chart.ci)}
 for(const chart of state.charts){
  if(!chart.spec.pair)continue;
  for(const other of state.charts)if(other!==chart&&other.spec.pair===chart.spec.pair){chart.yd=[Math.min(chart.yd[0],other.yd[0]),Math.max(chart.yd[1],other.yd[1])]}
 }
 for(const chart of state.charts){
  const {spec}=chart;
  chart.card.querySelector('.latest').innerHTML=chart.series.filter(s=>s.points.length).map(s=>`<span title="${esc(s.label)}"><i class="dot" style="background:${s.color}"></i><b class="num">${fmtValue(s.points.at(-1).y)}</b></span>`).join('');
  draw(chart);
 }
 restoreHover();
}
function restoreHover(){const h=state.hover;if(!h)return;broadcast(h.x,state.charts.find(c=>c.spec.id===h.id),h.curve,{clientX:h.clientX,clientY:h.clientY})}
function emptyText(spec){
 if(!state.selected.size)return '请从左侧勾选需要比较的训练';
 if(!state.trajectories.length)return state.error?'历史加载暂时失败，正在重试':'正在加载已保存的训练历史…';
 if(!visibleTrajectories().length)return '所有训练都已在图例中隐藏';
 if(spec.curve)return `暂无已完成的${SUITES[settings.suite]}`;
 return state.zoom?'此缩放范围内没有数据':spec.field?'等待训练记录':`暂无${SUITES[spec.suite||settings.suite]}记录`;
}
function draw(chart){
 const {spec,plot}=chart,W=plot.clientWidth,H=plot.clientHeight;
 chart.ready=false;if(!W||!chart.series)return;
 let [xmin,xmax]=chart.xd;if(xmax<=xmin)xmax=xmin+1;
 const vis=chart.series.map(s=>({...s,points:s.points.filter(p=>p.x>=xmin&&p.x<=xmax)}));
 if(!vis.some(s=>s.points.length)){plot.innerHTML=`<div class="empty">${emptyText(spec)}</div>`;return}
 let [ymin,ymax]=chart.yd,yt;
 const floor0=spec.floor0&&ymin>=0;
 if(spec.domain){[ymin,ymax]=spec.domain;yt={ticks:[1,2,3,4,5,6],step:1}}
 else{
  if(ymin===ymax){const d=Math.max(Math.abs(ymin)*.1,1e-6);ymin-=d;ymax+=d}
  const pad=(ymax-ymin)*.06;ymin-=pad;ymax+=pad;if(floor0&&ymin<0)ymin=0;
  yt=niceTicks(ymin,ymax,H>300?6:4);ymin=yt.ticks[0];ymax=yt.ticks.at(-1);if(floor0&&ymin<0){ymin=0;yt.ticks=yt.ticks.filter(v=>v>=0)}
 }
 const ylabels=yt.ticks.map(v=>axisLabel(v,yt.step));
 const L=Math.round(Math.max(...ylabels.map(s=>s.length))*6.3+14),Rm=14,T=10,B=24,pw=W-L-Rm,ph=H-T-B;
 const X=x=>L+(x-xmin)/(xmax-xmin)*pw,Y=y=>T+(ymax-y)/(ymax-ymin)*ph,inv=px=>xmin+(px-L)/pw*(xmax-xmin);
 let html='';
 yt.ticks.forEach((v,i)=>{const y=Y(v).toFixed(1);html+=`<line class="${i===0?'baseline':'grid'}" x1="${L}" x2="${W-Rm}" y1="${y}" y2="${y}"/><text x="${L-8}" y="${(+y+4).toFixed(1)}" text-anchor="end">${ylabels[i]}</text>`});
 if(spec.curve){const every=pw<330?3:pw<520?2:1;for(let r=1;r<=xmax;r++)if(r===xmax||(r-1)%every===0&&(every===1||xmax-r>=every/2))html+=`<text x="${X(r).toFixed(1)}" y="${H-6}" text-anchor="middle">${r}</text>`}
 else{const xt=niceTicks(xmin,xmax,Math.max(2,Math.floor(pw/95)));for(const v of xt.ticks)if(v>=xmin-1e-9&&v<=xmax+1e-9)html+=`<text x="${X(v).toFixed(1)}" y="${H-6}" text-anchor="middle">${axisLabel(v,xt.step,settings.axis)}</text>`}
 chart.stageMarkers=[];
 const weight=spec.field?Number(settings.smoothing):0,pts=g=>g.map(p=>X(p.x).toFixed(1)+','+Y(p.y).toFixed(1)).join(' ');
 for(const s of vis){
  if(!s.points.length)continue;
  const groups=segments(s.points);
  html+=`<g class="series" data-run="${esc(s.name)}" style="--c:${s.color}">`;
  for(const g of groups){
   if(chart.ci){const valid=g.filter(p=>isNum(p.lo)&&isNum(p.hi));if(valid.length>1)html+=`<polygon class="band" points="${valid.map(p=>X(p.x).toFixed(1)+','+Y(p.lo).toFixed(1)).concat([...valid].reverse().map(p=>X(p.x).toFixed(1)+','+Y(p.hi).toFixed(1))).join(' ')}"/>`;else if(valid.length)html+=`<line class="gap" x1="${X(valid[0].x)}" x2="${X(valid[0].x)}" y1="${Y(valid[0].lo)}" y2="${Y(valid[0].hi)}"/>`}
   if(weight>0)html+=`<polyline class="raw" points="${pts(g)}"/>`;
   html+=`<polyline class="line" points="${pts(weight>0?smooth(g,weight):g)}"/>`;
  }
  if(!spec.curve){
   const trajectory=state.trajectories.find(t=>t.name===s.name),drawn=groups.flatMap(g=>weight>0?smooth(g,weight):g);
   for(const stage of trajectory?.transitions||[]){
    const boundary=axisValue(stage,trajectory);if(!isNum(boundary)||boundary<xmin||boundary>xmax)continue;
    const p=drawn.find(p=>p.update>=stage.update);if(!p)continue;
    chart.stageMarkers.push({name:s.name,x:p.x,label:stage.label,update:stage.update});
    html+=`<circle class="pt" cx="${X(p.x).toFixed(1)}" cy="${Y(p.y).toFixed(1)}" r="4"><title>${esc(stage.label)} · 切换后首个记录 · 更新 ${fmt(p.update,0)}</title></circle>`;
   }
  }
  for(let i=1;i<groups.length;i++){const a=groups[i-1].at(-1),b=groups[i][0];html+=`<line class="gap" x1="${X(a.x)}" y1="${Y(a.y)}" x2="${X(b.x)}" y2="${Y(b.y)}"><title>此空档没有评估点</title></line>`}
  html+='</g>';
 }
 html+=`<line class="cross" x1="0" x2="0" y1="${T}" y2="${T+ph}" visibility="hidden"/><g class="fps"></g><rect class="zoom" x="0" y="${T}" width="0" height="${ph}"/><rect class="hit" x="${L}" y="0" width="${pw}" height="${H-B+4}"/>`;
 plot.innerHTML=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(spec.title)}">${html}</svg><div class="tip"></div>`;
 Object.assign(chart,{ready:true,vis,X,Y,inv,L,Rm,W,xmin,xmax,svg:plot.querySelector('svg'),tip:plot.querySelector('.tip')});
 if(state.focusRun)applyRunFocus();
 bindChart(chart);
}
function bindChart(chart){
 const {svg,spec}=chart,zoomRect=svg.querySelector('.zoom');let drag=null;
 const local=e=>{const box=svg.getBoundingClientRect();return Math.max(chart.L,Math.min(chart.W-chart.Rm,(e.clientX-box.left)/box.width*chart.W))};
 svg.onpointermove=e=>{
  const px=local(e);
  if(drag!=null){zoomRect.setAttribute('x',Math.min(drag,px));zoomRect.setAttribute('width',Math.abs(px-drag));return}
  const x=spec.curve?Math.round(chart.inv(px)):chart.inv(px);
  state.hover={x,curve:!!spec.curve,id:spec.id,clientX:e.clientX,clientY:e.clientY};broadcast(x,chart,!!spec.curve,e);
 };
 svg.onpointerleave=()=>{if(drag==null){state.hover=null;broadcast(null)}};
 svg.onpointerdown=e=>{if(spec.curve||e.button!==0)return;drag=local(e);svg.setPointerCapture(e.pointerId);broadcast(null)};
 svg.onpointerup=e=>{if(drag==null)return;const end=local(e),start=drag;drag=null;zoomRect.setAttribute('width',0);if(Math.abs(end-start)>8){state.zoom=[chart.inv(Math.min(start,end)),chart.inv(Math.max(start,end))];state.hover=null;renderCharts();renderToolbar()}};
 svg.onpointercancel=()=>{drag=null;zoomRect.setAttribute('width',0);broadcast(null)};
 svg.ondblclick=()=>{if(state.zoom){state.zoom=null;renderCharts();renderToolbar()}};
}
function broadcast(x,source,curve,event){
 for(const chart of state.charts){
  if(!chart.ready)continue;
  if(x==null||!!chart.spec.curve!==!!curve){hideFocus(chart);continue}
  focusChart(chart,x,chart===source?event:null);
 }
}
function hideFocus(chart){chart.svg.querySelector('.cross').setAttribute('visibility','hidden');chart.svg.querySelector('.fps').innerHTML='';chart.tip.style.display='none'}
function focusChart(chart,x,event){
 if(x<chart.xmin||x>chart.xmax){hideFocus(chart);return}
 const rows=chart.vis.map(s=>({s,p:nearest(s.points,x)})).filter(r=>r.p),cross=chart.svg.querySelector('.cross'),cx=chart.X(x).toFixed(1);
 cross.setAttribute('x1',cx);cross.setAttribute('x2',cx);cross.setAttribute('visibility','visible');
 chart.svg.querySelector('.fps').innerHTML=rows.map(({s,p})=>`<circle class="fp" cx="${chart.X(p.x)}" cy="${chart.Y(p.y)}" r="5" style="fill:${s.color}"/>`).join('');
 if(!event){chart.tip.style.display='none';return}
 const spec=chart.spec,tip=chart.tip;
 const head=spec.curve?`第 ${x} 回合 · ${EVAL_VIEWS[settings.evaluationView]}`:`${AXES[settings.axis]} ≈ ${settings.axis==='training_hours'?duration(x*3600):fmt(x,0)} · 最近记录`;
 tip.innerHTML=`<div class="tip-head">${head}</div>`+rows.sort((a,b)=>b.p.y-a.p.y).map(({s,p})=>{
  const stages=(chart.stageMarkers||[]).filter(m=>m.name===s.name&&Math.abs(chart.X(m.x)-chart.X(x))<=8);
  const stageInfo=stages.map(m=>`<br>阶段切换：${esc(m.label)} · 更新 ${fmt(m.update,0)}`).join('');
  return `<div class="tip-row"><i class="dot" style="background:${s.color}"></i><span>${esc(s.label)}</span><b>${fmtValue(p.y)}</b></div><small>${spec.curve?'':compact(p.steps)+' 步 · '}更新 ${fmt(p.update,0)}${!spec.curve&&isNum(p.hours)?' · 训练 '+duration(p.hours*3600):''}${p.n?' · '+p.n+' 局':''}${chart.ci&&isNum(p.lo)?'<br>95% 区间 ['+fmtValue(p.lo)+', '+fmtValue(p.hi)+']':''}${stageInfo}</small>`;
 }).join('');
 tip.style.display='block';
 // Follow the cursor on both axes; prefer staying inside the plot, otherwise spill past it but stay in the viewport.
 const box=chart.plot.getBoundingClientRect(),w=tip.offsetWidth,h=tip.offsetHeight,gap=14,root=document.documentElement;
 const vw=root.clientWidth,vh=root.clientHeight,mx=event.clientX,my=event.clientY;
 let left=mx+gap;
 if(left+w>box.right)left=mx-gap-w>=box.left?mx-gap-w:(mx+gap+w<=vw-4?mx+gap:mx-gap-w);
 left=Math.max(4,Math.min(left,vw-w-4));
 let top=my+gap;
 if(top+h>vh-4)top=my-gap-h;
 top=Math.max(4,top);
 tip.style.left=(left-box.left)+'px';tip.style.top=(top-box.top)+'px';
}
function applyRunFocus(){
 const name=state.focusRun;$('charts').classList.toggle('charts-focus',!!name);
 document.querySelectorAll('#charts .series').forEach(g=>g.classList.toggle('focus',g.dataset.run===name));
}
function focusRun(name){if(state.focusRun===name)return;state.focusRun=name;applyRunFocus()}

/* ---------- live status ---------- */
function modificationsCard(t){
 const rows=t.modifications||[],plugins=rows.filter(r=>r.source==='JSON 插件');
 const preview=(plugins.length?plugins:rows.slice(0,2)).map(r=>`<span class="modification-chip" title="${esc(r.detail)}">${esc(r.label)}</span>`).join('');
 return `<div class="modifications-card"><div>${preview}</div><button data-details="${esc(t.name)}">当前修正 · ${rows.length} 项</button></div>`;
}
function modificationsDetails(t){
 const rows=t.modifications||[];
 return `<section class="modifications-detail"><h4>当前生效修正 · ${rows.length} 项</h4>${rows.length?`<ul>${rows.map(r=>`<li><b>${esc(r.label)}</b> <small>${esc(r.source)}</small><p>${esc(r.detail)}</p></li>`).join('')}</ul>`:'<p>暂无修正记录。</p>'}</section>`;
}
function acceptLiveStatus(name,incoming){
 const known=state.live[name];
 if(known&&(incoming.heartbeat||0)<(known.heartbeat||0))return;
 // Raw trainer updates can arrive before the observer's enriched status.
 state.live[name]=incoming.training_kind==='supervised-distillation'&&known?.distillation
  ?{...known,...incoming,distillation:incoming.distillation||known.distillation}:incoming;
}
function liveCard(t){
 const s=state.live[t.name]||t.status||{},latest=t.metrics.at(-1)||{},cfg=t.config||{};
 if(s.distillation)return distillationLiveCard(t,s);
 const now=Date.now()/1000+state.serverOffset,age=now-(s.heartbeat||0),stale=age>(cfg.display_only?30:5);
 const sampling=s.phase==='sampling',optimizing=s.phase==='optimizing',auxiliary=s.phase==='auxiliary',learning=optimizing||auxiliary;
 const pipeline=s.pipeline_batch_preparation??cfg.pipeline_batch_preparation;
 const phase=sampling&&pipeline?'采样 + 并行准备':(PHASES[s.phase]||s.phase||'未知阶段');
 const liveSampleSpeed=s.sampling_samples_per_second??s.live_samples_per_second;
 const sampleSpeed=sampling?(liveSampleSpeed??latest.sampling_samples_per_second):(s.last_sampling_samples_per_second??latest.sampling_samples_per_second??s.live_samples_per_second);
 const overall=s.overall_samples_per_second??latest.samples_per_second;
 const auxElapsed=(s.heartbeat||now)-(s.phase_started_at||now);
 const optimization=auxiliary?(auxElapsed>0?(s.optimizer_samples_done||0)/auxElapsed:null):optimizing?s.optimizer_samples_per_second:(s.last_optimizer_samples_per_second??latest.optimizer_samples_per_second);
 const done=sampling?s.samples_done:learning?s.optimizer_samples_done:null;
 // Older PPG telemetry retains the policy-phase denominator; derive the auxiliary workload from the frozen config.
 const auxTarget=s.auxiliary_samples_target??(cfg.envs*cfg.rollout*cfg.ppg_policy_updates*cfg.ppg_aux_epochs);
 const target=sampling?s.samples_target:auxiliary?(isNum(auxTarget)&&auxTarget>0?auxTarget:null):optimizing?s.optimizer_samples_target:null;
 const percent=target?Math.min(100,100*(done||0)/target):0;
 const sampleS=latest.sampling_s??((latest.inference_s||0)+(latest.environment_s||0)),prepS=latest.batch_preparation_s||0,learnS=latest.learning_s||0,total=s.last_update_seconds??latest.update_seconds;
 const parts=[[sampleS,'var(--seg-a)',pipeline?'采样（含并行准备）':'采样'],[prepS,'var(--seg-b)',pipeline?'准备收尾':'准备批次'],[learnS,'var(--seg-c)','优化']],partSum=parts.reduce((n,p)=>n+(p[0]||0),0)||1;
 const es=t.eval_status||{},lastEval=t.evaluations.filter(e=>e.status==='complete').at(-1);
 const evalLine=es.phase==='running'?`<span title="${SUITES[es.suite]||''} · 更新 ${fmt(es.update,0)}${isNum(es.partial_mean)?' · 当前均值 '+fmt(es.partial_mean,0):''}">评估中</span><div class="progress"><div style="width:${es.total?100*es.completed/es.total:0}%"></div></div><span class="num">${fmt(es.completed,0)}/${fmt(es.total,0)}</span>`
  :lastEval?`<span title="最近${SUITES[lastEval.suite]||''} · 更新 ${fmt(lastEval.update,0)}">J <b class="num">${fmt(lastEval.net_objective_statistics?.mean,0)}</b></span>`:'<span>等待评估</span>';
 const speed=(label,value,hint)=>`<div class="speed" title="${hint}"><span>${label}</span><strong class="num">${isNum(value)?fmt(value/1000,1)+"k":"—"}</strong></div>`;
 const pill=stale?`<span class="pill stale" title="最后心跳 ${ago(age)}"><i></i>延迟</span>`:`<span class="pill live-pulse" title="${esc(phase)}"><i></i>${esc(PHASES[s.phase]||phase)} <b class="num" data-since="${s.phase_started_at||''}"></b></span>`;
 const breakdownTip=(auxiliary?'上一轮更新耗时（非当前辅助阶段）':'最近更新耗时')+'：'+parts.map(([v,,l])=>`${l} ${fmt(v,2)}s`).join(' · ')+` · 整轮 ${fmt(total,2)}s`;
 const control=s.race_control||s.controller,coefficients=control?.coefficients;
 const direct=cfg.direct_race_power===true||cfg.reward_components?.join(',')==='quality,protoss,zerg,terran';
 const coefficientLine=direct&&coefficients?.length===3?`<div class="control-row coefficients"><span class="control-label">奖励系数</span>${['P','Z','T'].map((race,i)=>`<span><small>${race}</small><b>${fmt(coefficients[i],3)}×</b></span>`).join('')}</div>`:'';
 const shareTarget=control?.target||cfg.share_target||[.5,.25,.25];
 const shareLine=control?.ema?`<div class="control-row shares" title="${direct?'与训练相同回合权重的综合战力':'终局战力'}，每局归一化后平均，再平滑；中立不计入。控制版本 ${control.version}"><span class="control-label">${direct?'综合配比':'实测配比'}</span><span>P ${fmt(control.ema[0]*100,1)}% / Z ${fmt(control.ema[1]*100,1)}% / T ${fmt(control.ema[2]*100,1)}%</span><span class="control-target">目标 ${shareTarget.map(value=>fmt(value*100,1)).join(' / ')}</span></div>`:'';
 const quality=s.unified_quality,qualityLine=quality?['handoff','autonomous'].map((key,index)=>`<div class="control-row shares" title="固定评估 · 更新 ${quality.update??'—'} · 相对同族老师的战力保留率"><span class="control-label">${index?'自主保留':'接手保留'}</span><span>${['P','Z','T'].map((race,i)=>`${race} ${isNum(quality[key]?.[i])?fmt(quality[key][i]*100,1)+'%':'—'}`).join(' / ')}</span></div>`).join(''):'';
 return `<article class="card live" style="--c:${color(t.name)}" data-run="${esc(t.name)}">
 <div class="live-top"><div class="live-title"><strong data-details="${esc(t.name)}" title="${esc(t.name)}">${esc(t.label||t.name)}</strong></div>${pill}</div>
 <div class="live-facts num"><span title="当前更新">#${fmt((s.update||0)+1,0)}</span><span title="累计采样步数">${compact(s.steps??latest.steps)}</span><span title="累计训练时长${isNum(cfg.hours)?' / 预算 '+fmt(cfg.hours,1)+' h':''}">${duration((latest.training_hours||0)*3600)}</span><span class="eval-line">${evalLine}</span></div>
 <div class="progress" title="${esc(phase)}${target?` · ${fmt(done||0,0)} / ${fmt(target,0)} ${sampling?'步':'样本'}`:''}${learning&&isNum(s.optimization_epoch)?` · epoch ${s.optimization_epoch}/${s.optimization_epochs}`:''}"><div style="width:${percent}%"></div></div>
 <div class="speeds">${speed('采样',sampleSpeed,sampling&&isNum(liveSampleSpeed)?'采样吞吐（步/秒）· 最近 2 秒':'采样吞吐（步/秒）· 上一轮均值')}${speed('整体',overall,'整体更新吞吐（步/秒）· 含采样、优化与保存')}${speed(auxiliary?'辅助':'优化',optimization,auxiliary?'辅助学习吞吐（样本/秒）· 本阶段均值':optimizing?'优化吞吐（样本/秒）· 最近 2 秒':'优化吞吐（样本/秒）· 上一轮均值')}</div>
 <div class="breakdown" title="${breakdownTip}">${parts.map(([v,c])=>`<div style="flex:${Math.max(0,v||0)/partSum};background:${c}"></div>`).join('')}</div>
 <div class="live-control num">${coefficientLine}${shareLine}${qualityLine}</div>${modificationsCard(t)}</article>`;
}
function renderLive(){
 renderTrainingParameters();
 const active=state.trajectories.filter(t=>t.active);
 $('sec-live').classList.toggle('hidden',!active.length||settings.tab==='distillation');
 $('live-aside').textContent='';
 $('live').innerHTML=active.map(liveCard).join('');
 tickClocks();
}
function tickClocks(){const now=Date.now()/1000+state.serverOffset;document.querySelectorAll('[data-since]').forEach(node=>{const start=Number(node.dataset.since);node.textContent=start?duration(now-start):''});document.querySelectorAll('[data-until]').forEach(node=>{node.textContent=duration(Number(node.dataset.until)-now)})}

const distillationData=t=>(state.live[t.name]||t.status||{}).distillation;
const distillationPhase=s=>({training:'蒸馏中','distributed-optimizing':'蒸馏训练中','preparing-distributed-batches':'准备训练样本',collecting:'采集学生纠错','processing-corrections':'整理纠错数据','loading-training-data':'加载训练数据','saving-corrections':'保存纠错数据',evaluating:'argmax评估中',initialized:'初始化完成','development-complete':'开发评估完成',completed:'已完成',failed:'失败',interrupted:'已中断'}[s.phase]||PHASES[s.phase]||s.phase);
const retention=v=>isNum(v)?fmt(100*v,2)+'%':'—';
function distillationLiveCard(t,s){
 return `<article class="card live" data-run="${esc(t.name)}" style="--c:${color(t.name)}">${distillationSummary(t,s)}</article>`;
}
function distillationSummary(t,s,detailed=false){
 const d=s.distillation||{},last=t.metrics.at(-1)||{},evaluations=completeEvals(t,'full'),evaluated=evaluations.filter(e=>e.distillation_retention).at(-1),ref=t.teacher_baseline_reference;
 const displayedRatio=key=>{const spec=DISTILLATION.find(m=>m.key===key),points=evaluations.map(e=>({y:spec.value(e)}));return (settings.evaluationView==='rolling'?points.map((p,i)=>windowMean(points.slice(Math.max(0,i-9),i+1).reverse())):points).filter(p=>p&&isNum(p.y)).at(-1)?.y/100};
 const r={objective:displayedRatio('distill-j'),final_power:displayedRatio('distill-final')};
 const setup=t.distillation_setup,router=setup?.router;
 const routing=router?`<p class="hero-rank-sub">${Object.keys(router.specialists||{}).map(esc).join('、')} → 各自专项老师；其他英雄 → 四老师，第 ${router.lock_round} 回合锁定。中立目标 5%–10%（不含上限）。</p><p class="hero-rank-sub">路由校准 ${fmt(router.confirmation_games,0)} 局：${(router.confirmation_shares||[]).map((v,i)=>['T','P','Z','中立'][i]+' '+retention(v)).join(' · ')}。监督目标：${esc(setup.loss)}。</p>`:'';
 const reference=routing+(ref?`<div class="hero-rank-sub">展示分母：老师 argmax ${fmt(ref.cases,0)} 局（每英雄 ${ref.per_hero} 局） · 原选优评估保留</div>`:'');
 const facts=[['更新',fmt(s.update??last.update,0)],['环境采样',compact(s.steps??last.steps)],['监督总损失',fmt(last.supervised_loss??s.supervised_loss,3)],['优化样本/秒',fmt(last.optimizer_samples_per_second,0)],['学习率',fmtValue(s.learning_rate??last.learning_rate??d.learning_rate)],['综合保留率',retention(r.objective??r.natural_objective)],['终局保留率',retention(r.final_power??r.natural_final)]];
 const evaluation=evaluated?`评估更新 ${fmt(evaluated.update,0)} · ${settings.evaluationView==='rolling'?'滑窗 10 点（不足时按已有点）':'最近 1 点'} · 保留率与曲线口径一致`:'等待完整评估';
 const finalResult=s.phase==='completed'&&s.fixed_budget_completed&&s.ratios?`<div class="hero-rank-sub">独立最终评估 · 综合 ${retention(s.ratios.objective)} · 终局 ${retention(s.ratios.final_power)} · ${s.requested_cycles==null?'定时续训已结束':`固定预算 ${fmt(s.completed_cycles,0)} 轮已完成`}</div>`:'';
 return `<div class="live-top"><div class="live-title"><strong data-details="${esc(t.name)}">${esc(t.label||t.name)}</strong></div><span class="pill">${esc(distillationPhase(s)||statusLabel(t))}</span></div><div class="live-facts num">${facts.map(([label,value])=>`<span>${label} <b>${value}</b></span>`).join('')}</div><div class="hero-rank-sub">${evaluation}</div>${finalResult}${detailed?reference:''}`;
}
function distillationParameters(d){
 return [['学生结构',`${d.layers}层 × ${d.width}宽 · 单位嵌入秩${d.unit_embedding_rank}`],['老师更新',Object.entries(d.teacher_updates).map(([k,v])=>k+' '+fmt(v,0)).join(' / ')],['监督配方',`${fmt(100*d.kl_weight,0)}% KL + ${fmt(100*d.hard_weight,0)}% 硬标签`],['当前学习率',d.learning_rate??'—'],['每次更新样本',`${d.global_batch}（${d.world_size} × ${d.per_rank_batch}）`],['数据配比',`老师${fmt(100*d.teacher_fraction,0)}% / 学生纠错${fmt(100*d.correction_fraction,0)}%`],['冻结动作上限',fmt(100*d.freeze_action_cap,0)+'% / 每个分组'],['老师门控',`第${d.lock_round}回合锁定 · T/P/Z系数 ${d.gate_multipliers_TPZ.map(v=>fmt(v,4)).join(' / ')}`],['评估执行','全部取最大概率合法动作（argmax）'],['独立评估样本',`开发各${d.development_cases_each}局 · 最终各${d.final_cases_each}局`],['训练 / 采集GPU',d.learner_gpus.join('、')+' / '+d.collector_gpus.join('、')],['最佳保存点',fmt(d.best_update,0)+' 更新']];
}
function renderDistillation(){
 const container=$('distillation'),shown=settings.tab==='distillation';container.classList.toggle('hidden',!shown);if(!shown)return;
 const runs=visibleTrajectories();
 container.innerHTML=runs.length?`<article class="card distillation-compact">${runs.map(t=>`<div class="distillation-row" style="--c:${color(t.name)}">${distillationSummary(t,state.live[t.name]||t.status||{})}</div>`).join('')}</article>`:'<div class="card distillation-compact">请在左侧选择蒸馏任务。</div>';
 tickClocks();
}

/* ---------- table ---------- */
function tableColumns(){
 const c=settings.caliber,pick=(base,bonus)=>c==='bonus'?[bonus]:c==='both'?[base,bonus]:[base];
 const evalCol=(key,label,get,digits=0)=>({key,label,get:t=>{const es=completeEvals(t);return settings.evaluationView==='recent'?(es.length?get(es.at(-1)):null):windowMean(es.slice(-10).reverse().map(e=>({y:get(e)})))?.y},prev:t=>{const es=completeEvals(t).slice(0,-1);return settings.evaluationView==='recent'?(es.length?get(es.at(-1)):null):windowMean(es.slice(-10).reverse().map(e=>({y:get(e)})))?.y},digits,delta:true});
 return[
  {key:'run',label:'训练',left:true},
  {key:'state',label:'状态',left:true,get:t=>t.active?1:0},
  {key:'steps',label:'步数 / 样本使用',get:t=>t.status.steps??t.metrics.at(-1)?.steps,show:compact},
  {key:'eval',label:'评估步数',get:t=>completeEvals(t).at(-1)?.steps},
  evalCol('j','J',e=>e.net_objective_statistics?.mean),
  ...pick(evalCol('early','前 6 回合',e=>e.base_early_statistics?.mean),evalCol('earlyb','前 6 回合 加成',e=>e.early_statistics?.mean)),
  ...pick(evalCol('r15','R15',e=>e.base_rounds?.[15]?.mean),evalCol('r15b','R15 加成',e=>e.rounds?.[15]?.mean)),
  {key:'tavern',label:'R10 酒馆',get:t=>completeEvals(t).filter(e=>e.round10_tavern_statistics).at(-1)?.round10_tavern_statistics?.mean,digits:2}];
}
function renderTable(){
 const cols=tableColumns(),ts=[...state.trajectories],{key,dir}=state.sort,col=cols.find(c=>c.key===key);
 if(col?.get)ts.sort((a,b)=>{const x=col.get(a),y=col.get(b);return (isNum(y)-isNum(x))||(isNum(x)&&isNum(y)?dir*(x-y):0)});
 $('table-head').innerHTML='<tr>'+cols.map(c=>`<th class="${c.left?'left ':''}${c.get?'sortable':''}" data-sort="${c.get?c.key:''}">${c.label}<span class="arrow">${key===c.key?(dir>0?'↑':'↓'):''}</span></th>`).join('')+'</tr>';
 const best={};
 for(const c of cols)if(c.delta&&ts.length>1){const vals=ts.filter(t=>!state.hidden.has(t.name)).map(c.get).filter(isNum);if(vals.length>1)best[c.key]=Math.max(...vals)}
 $('table-body').innerHTML=ts.map(t=>{
  const e=completeEvals(t).at(-1),current=t.status.update??t.metrics.at(-1)?.update;
  const cells=cols.map(c=>{
   if(c.key==='run')return `<td><div class="cell-run"><i class="dot" style="background:${color(t.name)}"></i><div><button data-details="${esc(t.name)}">${esc(t.label||t.name)}</button><button class="modifications-link" data-details="${esc(t.name)}">修正 ${(t.modifications||[]).length} 项</button></div></div></td>`;
   if(c.key==='state'){const failed=t.phase==='failed'||t.failure?.traceback;return `<td class="left ${failed?'state-bad':t.active?'state-live':'state-idle'}">${esc(statusLabel(t))}</td>`}
   if(c.key==='eval')return `<td ${e?`title="${e.statistics?.n??'—'} 局 · 落后 ${Math.max(0,(current||0)-e.update)} 次更新"`:''}>${e?compact(e.steps):'<span class="state-idle">—</span>'}</td>`;
   const v=c.get(t);if(!isNum(v))return '<td class="state-idle">—</td>';
   let delta=c.delta?'<span class="delta"></span>':'';
   if(c.delta){const p=c.prev(t);if(isNum(p)&&p!==0){const r=(v-p)/Math.abs(p)*100;if(Math.abs(r)>=.05)delta=`<span class="delta ${r>0?'up':'down'}" title="相对上一次${SUITES[settings.suite]} ${r>0?'+':''}${fmt(r,1)}%">${r>0?'▲':'▼'}</span>`}}
   return `<td><span class="${best[c.key]===v?'best':''}">${c.show?c.show(v):fmt(v,c.digits??0)}</span>${delta}</td>`;
  });
  return `<tr data-run="${esc(t.name)}" class="${state.hidden.has(t.name)?'dim':''}">${cells.join('')}</tr>`;
 }).join('')||`<tr><td colspan="${cols.length}" class="state-idle">${state.selected.size?'正在加载已保存的训练历史…':'请从左侧选择训练'}</td></tr>`;
 $('table-aside').textContent=[...new Set(visibleTrajectories().map(t=>SUITES[evaluationSuite(t)]))].join(' / ');
}

/* ---------- notices, toolbar ---------- */
function renderNotices(){
 const ts=state.trajectories,items=[],now=Date.now()/1000+state.serverOffset;
 const failed=ts.filter(t=>t.failure?.traceback||t.phase==='failed'||t.evaluations.some(e=>e.status==='failed'));
 if(failed.length)items.push(['bad',`<b>有训练或评估失败：</b>${failed.map(t=>esc(t.label||t.name)).join('、')}。点击训练名称查看失败记录。`]);
 const silent=ts.filter(t=>t.active&&now-((state.live[t.name]||t.status).heartbeat||0)>30);
 if(silent.length)items.push(['warn',`<b>心跳超过 30 秒未更新：</b>${silent.map(t=>esc(t.label||t.name)).join('、')}，请检查进程或长耗时步骤。`]);
  $('notices').innerHTML=items.map(([k,h])=>`<div class="notice ${k}">${h}</div>`).join('');
}
function renderToolbar(){
 document.documentElement.style.setProperty('--dashboard-columns',settings.columns);
 document.querySelectorAll('[data-setting="columns"] button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.value===settings.columns)));
 document.querySelectorAll('[data-tab]').forEach(b=>{b.classList.toggle('on',b.dataset.tab===settings.tab);b.setAttribute('aria-selected',b.dataset.tab===settings.tab)});
 document.querySelectorAll('.seg').forEach(seg=>{const k=seg.dataset.setting,v=k==='view'?(state.stages?'stages':'overall'):settings[k];seg.querySelectorAll('button').forEach(b=>b.classList.toggle('on',b.dataset.value===v))});
 document.querySelectorAll('.perf-only').forEach(n=>n.classList.toggle('hidden',settings.tab!=='performance'));
 document.querySelectorAll('.eval-only').forEach(n=>n.classList.toggle('hidden',settings.tab==='training'));
 AXES.steps=state.trajectories.some(t=>t.distillation_setup)?'环境采样步数':settings.tab==='distillation'||state.trajectories.length&&state.trajectories.every(isDistillation)?'样本使用次数':'采样步数';$('axis').options[0].textContent=AXES.steps;
 document.querySelectorAll('.toolbar > .ctrl:not(.perf-only):not(.eval-only):not(.hero-only):not(.layout-control)').forEach(n=>n.classList.toggle('hidden',['heroes','cards','units'].includes(settings.tab)));
 document.querySelectorAll('.toolbar > .ctrl.hero-only').forEach(n=>n.classList.toggle('hidden',settings.tab!=='heroes'));
 document.querySelector('.training-smoothing').classList.toggle('hidden',!['training','distillation'].includes(settings.tab));
 $('axis').value=settings.axis;$('smoothing').value=settings.smoothing;$('smoothing-value').textContent=Number(settings.smoothing).toFixed(2);$('ci').checked=settings.ci;
 $('reset-zoom').classList.toggle('hidden',!state.zoom);
 const raceLabel=settings.raceMode==='card'?'卡牌种族':'单位种族';
 $('footnote').textContent=settings.tab==='heroes'?`${settings.heroMetric==='objective'?'综合得分 J':'第 15 回合记录评分'} · ${EVAL_VIEWS[settings.evaluationView]} · 色条按${raceLabel} · 第 1 名为 100%`:'';
 if(settings.tab==='cards')$('footnote').textContent='第15回合最终战力占比 · 每局归一化后平均 · 同名普通卡与金卡合并';
 if(settings.tab==='units')$('footnote').textContent='第15回合单位组成 · 各单位每局平均数量 · 含有效临时援军，排除幻象';
 if(settings.tab==='distillation')$('footnote').textContent='战力保留率：学生 / 对应老师 · 独立评估';
}
function renderRankings(){
 const shown=['heroes','cards','units'].includes(settings.tab);$('hero-rankings').classList.toggle('hidden',!shown);$('charts').classList.toggle('hidden',shown);
 if(!shown)return;
 $('hero-rankings').setAttribute('aria-label',settings.tab==='units'?'单位组成':settings.tab==='cards'?'卡牌战力':'英雄天梯');
 if(['cards','units'].includes(settings.tab)){renderCardRankings(settings.tab==='units');return}
 const container=$('hero-rankings'),pageX=window.scrollX,pageY=window.scrollY;
 const positions=new Map([...container.querySelectorAll('.hero-rank-card')].map(card=>[card.dataset.run,card.querySelector('.hero-rank-list')?.scrollTop||0]));
 const previousMinHeight=container.style.minHeight;
 container.style.minHeight=container.getBoundingClientRect().height+'px';
 const runs=visibleTrajectories(),portraits=state.heroPortraits;
 $('hero-rankings').innerHTML=runs.map(t=>{
  const metricLabel=settings.heroMetric==='objective'?'综合得分 J':'第15回合战力';
  const suite=evaluationSuite(t),ranking=t.evaluation_views?.[settings.evaluationView]?.[settings.heroMetric==='objective'?'heroes_objective':'heroes'],rows=ranking?.rows||[];
  const mode=settings.raceMode==='card'?'card':'unit';
  const compositionPoints=rows.length?Math.min(...rows.map(row=>row[mode==='card'?'race_points_card':'race_points_unit']||0)):0;
  const weightTip=ranking?.weights?.map((w,i)=>`更新 ${ranking.updates[i]}：${fmt(w*100,1)}%${ranking.source_runs?.[i]&&ranking.source_runs[i]!==t.name?'（继承历史）':''}`).join('；')||'';
  const header=`<div class="hero-rank-head"><h3>${esc(t.label||t.name)}</h3><span class="num">${rows.length} 位英雄</span></div><div class="hero-rank-sub" title="${esc(weightTip)}">${EVAL_VIEWS[settings.evaluationView]} · ${metricLabel} · 最近 ${ranking?.points||0} 点 · ${fmt(rows.reduce((sum,row)=>sum+row.episodes,0),0)} 局${ranking?.latest_used_update!=null?' · 更新 '+fmt(ranking.latest_used_update,0):''}</div>`;
  const body=rows.length?`<div class="hero-rank-list" role="list">${rows.map(row=>{
   const pos=portraits?.heroes?.[row.hero];
   const avatar=pos?`background-image:url('${esc(portraits.image)}');background-size:${portraits.columns*24}px ${portraits.rows*24}px;background-position:${-pos[0]*24}px ${-pos[1]*24}px`:'';
   const shares=mode==='card'?row.race_shares_card:(row.race_shares_unit||row.race_shares);
   const hasNeutral=Array.isArray(shares)&&shares.length===4;
   const neutral=hasNeutral?`<i class="race-n" style="width:${shares[3]*100}%"></i>`:'';
   const coverage=row[mode==='card'?'race_points_card':'race_points_unit']??0;
   const composition=shares?`<span class="hero-race-mix" aria-label="P神族、Z虫族、T人族${hasNeutral?'、中立':''}战力构成" title="展示窗口实测构成 · ${mode==='card'?'卡牌':'单位'}种族 · 已记录 ${coverage}/${ranking.points} 点 · P/Z/T${hasNeutral?'/中立':''}战力占比，每局归一化后平均${hasNeutral?'':'，旧点未记录中立'}"><i class="race-p" style="width:${shares[0]*100}%"></i><i class="race-z" style="width:${shares[1]*100}%"></i><i class="race-t" style="width:${shares[2]*100}%"></i>${neutral}</span>`:`<span class="hero-race-missing">暂无种族数据</span>`;
   return `<div class="hero-rank-row" role="listitem" title="${esc(row.hero)} · ${metricLabel} ${fmt(row.score,2)} · 最近一次 ${fmt(row.latest,2)} · 共 ${row.episodes} 局"><span class="hero-rank-bar" style="--power:${Math.max(0,Math.min(100,row.percent))}%"></span><span class="hero-rank-number">${row.rank}</span><span class="hero-rank-avatar" role="img" aria-label="${esc(row.hero)}头像" style="${avatar}"></span><span class="hero-rank-identity"><span class="hero-rank-name">${esc(row.hero)}</span>${composition}</span><b class="hero-rank-score">${fmt(row.score,0)}</b><span class="hero-rank-percent">${fmt(row.percent,1)}%</span></div>`;
  }).join('')}</div>`:'<div class="hero-rank-empty">暂无英雄评估数据</div>';
  return `<article class="card hero-rank-card" data-run="${esc(t.name)}" style="--c:${color(t.name)}">${header}<div class="hero-race-legend"><span class="race-p">P 神族</span><span class="race-z">Z 虫族</span><span class="race-t">T 人族</span><span class="race-n">N 中立</span><span>${mode==='card'?'卡牌':'单位'}种族</span></div>${body}</article>`;
 }).join('')||'<div class="hero-rank-empty">请从左侧勾选训练任务</div>';
 container.querySelectorAll('.hero-rank-card').forEach(card=>{
  const list=card.querySelector('.hero-rank-list');
  if(list)list.scrollTop=positions.get(card.dataset.run)||0;
 });
 container.style.minHeight=previousMinHeight;
 if(window.scrollX!==pageX||window.scrollY!==pageY)window.scrollTo({left:pageX,top:pageY,behavior:'instant'});
}
function unitCompositionName(row){
 const assets={[row.unit]:{name:row.name,file:row.icon}};
 return `<span class="unit-composition-name">${Sc2UnitAssets.image(assets,row.unit)}<span>${esc(Sc2UnitAssets.name(assets,row.unit))}</span></span>`;
}
function renderCardRankings(units=false){
 const container=$('hero-rankings'),x=window.scrollX,y=window.scrollY;
 const scrolls=new Map([...container.querySelectorAll('.hero-rank-card')].map(c=>[c.dataset.run,c.querySelector('.hero-rank-list')?.scrollTop||0]));
 container.innerHTML=visibleTrajectories().map(t=>{
  const suite=evaluationSuite(t),ranking=t.evaluation_views?.[settings.evaluationView]?.[units?'units':'cards'],rows=ranking?.rows||[];
  const tip=ranking?.weights?.map((w,i)=>`更新 ${ranking.updates[i]}：${fmt(w*100,2)}%`).join('；')||'';
  const header=`<div class="hero-rank-head"><h3 title="${esc(t.label||t.name)}">${esc(t.label||t.name)}</h3></div><div class="hero-rank-sub" title="${esc(tip)}">${EVAL_VIEWS[settings.evaluationView]}${ranking?.latest_used_update!=null?' · 更新 '+fmt(ranking.latest_used_update,0):''}</div>`;
  const note=ranking?.points?`<div class="hero-rank-sub">${rows.length} 种${units?'单位':'卡牌'} · ${ranking.episodes} 局${units?' · 每局均数':' · 合计 '+fmt(rows.reduce((s,r)=>s+r.share,0)*100,1)+'%'}${ranking.zero_power_episodes?' · 排除 '+ranking.zero_power_episodes+' 局零战力':''}</div>`:'';
  const body=rows.length?`<div class="hero-rank-list" role="list">${rows.map(row=>`<div class="hero-rank-row card-share-row${units?' unit-composition-row':''}" role="listitem" title="${esc(row.name)}${units?' · 每局平均 '+fmt(row.count,4)+' 个':' · 综合占比 '+fmt(row.share*100,4)+'%'}">${units?'':`<span class="hero-rank-bar" style="--power:${row.share*100}%"></span>`}<span class="hero-rank-number">${row.rank}</span><span class="hero-rank-name">${units?unitCompositionName(row):esc(row.name)}</span><b class="hero-rank-score">${units?fmt(row.count,1):fmt(row.share*100,2)+'%'}</b></div>`).join('')}</div>`:`<div class="hero-rank-empty">暂无${units?'单位组成':'卡牌'}评估数据</div>`;
  return `<article class="card hero-rank-card card-share-card" data-run="${esc(t.name)}" style="--c:${color(t.name)}">${header}${note}${body}</article>`;
 }).join('')||'<div class="hero-rank-empty">请从左侧勾选训练任务</div>';
 container.querySelectorAll('.hero-rank-card').forEach(c=>{const list=c.querySelector('.hero-rank-list');if(list)list.scrollTop=scrolls.get(c.dataset.run)||0});
 if(window.scrollX!==x||window.scrollY!==y)window.scrollTo({left:x,top:y,behavior:'instant'});
}
async function loadHeroPortraits(){
 try{const response=await fetch('/api/hero-portraits');if(!response.ok)return;state.heroPortraits=await response.json();renderRankings()}catch(error){console.warn('英雄头像暂不可用',error)}
}
function render(){
 const pageX=window.scrollX,pageY=window.scrollY;
 const empty=!state.selected.size;
 $('blank').classList.toggle('hidden',!empty);
 for(const id of ['sec-table','sec-charts'])$(id).classList.toggle('hidden',empty);
 for(const sec of document.querySelectorAll('.section'))sec.classList.toggle('closed',settings.closed.includes(sec.dataset.section));
 renderToolbar();renderNotices();renderLive();renderTable();renderCharts();renderRankings();renderDistillation();renderHardware();
 if(window.scrollX!==pageX||window.scrollY!==pageY)window.scrollTo({left:pageX,top:pageY,behavior:'instant'});
}
function renderHardware(){
 const h=state.hardware||{},chips=[];
 chips.push(['CPU 整机',isNum(h.cpu_percent)?fmt(h.cpu_percent,0)+'%':'—',
  '整机全部'+(h.cpu_count?' '+h.cpu_count+' 个逻辑核心':'核心')+'的平均利用率；每5秒采集']);
 for(const gpu of h.gpus||[]){
  const details=[gpu.name];
  if(isNum(gpu.used_mb)&&isNum(gpu.total_mb))details.push('显存 '+fmt(gpu.used_mb/1024,1)+' / '+fmt(gpu.total_mb/1024,1)+' GB');
  if(isNum(gpu.temperature))details.push('温度 '+fmt(gpu.temperature,0)+'°C');
  chips.push(['GPU '+gpu.index,isNum(gpu.percent)?fmt(gpu.percent,0)+'%':'—',details.filter(Boolean).join(' · ')]);
 }
 if(!h.gpus?.length)chips.push(['GPU','—','未读取到GPU数据']);
 if(isNum(h.ram_used_gb))chips.push(['内存',fmt(h.ram_used_gb,0)+' GB',isNum(h.ram_percent)?fmt(h.ram_percent,0)+'%':'',true]);
 $('hw').innerHTML=chips.map(([k,v,title,opt])=>`<span class="hw-chip${opt?' opt':''}" title="${esc(title)}">${k}<b class="num">${v}</b></span>`).join('');
}
function renderConn(){
 const node=$('conn'),label=node.querySelector('span');
 if(state.paused){node.className='conn paused';label.textContent='已暂停刷新'}
 else if(state.error&&Date.now()-state.lastOk>4000){node.className='conn off';label.textContent='连接中断 · 重试中';node.title=state.error}
 else{node.className='conn';label.textContent=state.lastOk?'实时 · '+ago((Date.now()-state.lastOk)/1000):'连接中';node.title='数据来自只读接口'}
}

/* ---------- details dialog ---------- */
function showDetails(name){
 const t=state.trajectories.find(t=>t.name===name);if(!t)return;
 const latest=t.metrics.at(-1)||{},cfg=t.config||{};
 $('detail-dot').style.background=color(t.name);$('detail-title').textContent=t.label||t.name;
 const distill=distillationData(t);
 if(t.distillation_setup){
  const setup=t.distillation_setup;
  $('detail-content').innerHTML=distillationSummary(t,state.live[t.name]||t.status||{},true)+`<div class="facts">${[['环境并行数',setup.batch],['每轮采样步数',setup.rollout],['每轮优化次数',setup.updates_per_cycle],['每次优化样本',setup.minibatch]].map(([k,v])=>`<div><span>${k}</span><b>${fmt(v,0)}</b></div>`).join('')}</div>`;
  $('details').showModal();return;
 }
 if(distill){
  $('detail-content').innerHTML=`<div class="distillation-parameters">${[['当前更新',fmt((state.live[t.name]||t.status).update,0)],['新增更新',fmt(distill.new_updates,0)],['样本使用次数',fmt(distill.training_examples,0)],...distillationParameters(distill)].map(([k,v])=>`<div><span>${esc(k)}</span><b>${esc(v)}</b></div>`).join('')}</div>`;
  $('details').showModal();return;
 }
 const facts=[['运行名称',`<span class="mono">${esc(t.name)}</span>`],['状态',esc(statusLabel(t))],['当前更新',fmt(t.status.update??latest.update,0)],['累计采样',fmt(t.status.steps??latest.steps,0)+' 步'],['训练时长',duration((latest.training_hours||0)*3600)+(isNum(cfg.hours)?' / '+fmt(cfg.hours,1)+' h':'')],['参数量',fmt(t.parameters,0)],['续训次数',fmt(t.resume_count||0,0)],...trainingParameters(t).map(([label,value])=>['当前'+label,fmtValue(value)]),['环境 × rollout',`${fmt(cfg.envs,0)} × ${fmt(cfg.rollout,0)}`],['历史记录',fmt(t.metrics.length,0)+' 次更新'],['评估记录',fmt(t.evaluations.length,0)+' 次'],['最近优化',fmt(latest.optimizer_batches,0)+' 个批次']];
 const evals=completeEvals(t).slice(-15).reverse();
 const evalTable=evals.length?`<h4>最近 ${evals.length} 次${SUITES[settings.suite]}</h4><div class="table-wrap"><table><thead><tr><th>更新</th><th>采样步数</th><th>J</th><th>第 15 回合 · 真实</th><th>第 10 回合酒馆</th><th>局数</th></tr></thead><tbody>${evals.map(e=>`<tr><td>${fmt(e.update,0)}</td><td>${compact(e.steps)}</td><td>${fmt(e.statistics?.mean,0)}</td><td>${fmt(e.base_rounds?.[15]?.mean,0)}</td><td>${fmt(e.round10_tavern_statistics?.mean,2)}</td><td>${e.statistics?.n??'—'}</td></tr>`).join('')}</tbody></table></div>`:'';
 $('detail-content').innerHTML=`<div class="facts">${facts.map(([k,v])=>`<div><span>${k}</span><b>${v}</b></div>`).join('')}</div>${modificationsDetails(t)}${evalTable}${t.failure?.traceback?`<details open><summary>失败记录</summary><pre>${esc(t.failure.traceback)}</pre></details>`:''}<details><summary>续训阶段（${(t.members||[]).length}）</summary><pre>${esc((t.members||[]).join('\n'))}</pre></details><details><summary>完整配置</summary><pre>${esc(JSON.stringify(cfg,null,2))}</pre></details>`;
 $('details').showModal();
}

/* ---------- polling ---------- */
async function poll(force=false){
 if(state.paused&&!force)return;
 if(state.busy){if(force)state.pending=true;return}
 state.busy=true;
 try{
  if(!state.initialized)await loadRuns();
  const stages=state.stages,names=[...state.selected];
  let next={trajectories:[],now:Date.now()/1000};
  if(names.length){
   const cursors=Object.fromEntries(names.map(name=>[name,historyCache.get((stages?'stages:':'overall:')+name)?.cursor]).filter(([,token])=>token));
   const response=await fetch('/api/chart-data?compact=1&stages='+(stages?'1':'0')+'&names='+encodeURIComponent(names.join(','))+'&cursors='+encodeURIComponent(JSON.stringify(cursors)),{cache:'no-store'});
   if(!response.ok)throw Error('读取失败（HTTP '+response.status+'）');next=await response.json();
  }
  if(stages!==state.stages||names.join(',')!==[...state.selected].join(','))return;
  if(names.length)next=mergeHistory(next,stages);
  state.trajectories=next.trajectories;state.serverOffset=next.now-Date.now()/1000;if(next.hardware)state.hardware=next.hardware;
  for(const t of state.trajectories)acceptLiveStatus(t.name,t.status);
  state.lastOk=Date.now();state.error=null;render();
 }catch(error){state.error=error.message;console.error(error)}
 finally{state.busy=false;renderConn();if(state.pending){state.pending=false;poll(true)}}
}
async function pollLive(){
 if(state.paused||state.liveBusy||document.hidden)return;
 const names=state.trajectories.filter(t=>t.active).map(t=>t.name);
 state.liveBusy=true;
 try{
  const response=await fetch('/api/live?names='+encodeURIComponent(names.join(',')),{cache:'no-store'});if(!response.ok)throw Error('实时状态读取失败');
  const data=await response.json();if(state.paused)return;
  state.serverOffset=data.now-Date.now()/1000;
  if(data.hardware){state.hardware=data.hardware;renderHardware()}
  for(const row of data.runs)acceptLiveStatus(row.name,row.status);
  state.lastOk=Date.now();state.error=null;renderLive();renderDistillation();
 }catch(error){state.error=error.message}
 finally{state.liveBusy=false;renderConn()}
}
async function setView(stages){
 if(stages===state.stages)return;
 const prior=state.runs.filter(r=>state.selected.has(r.name));
 state.stages=stages;state.selected=new Set(stages?prior.flatMap(r=>r.ancestors||r.members||[r.name]):prior.map(r=>r.name));
 remember();state.selected=new Set();state.initialized=false;state.zoom=null;state.hidden.clear();renderToolbar();
 try{await loadRuns();await poll(true)}catch(error){state.error=error.message;console.error(error)}
}

/* ---------- theme & events ---------- */
function applyTheme(){
 const t=settings.theme;if(t==='light'||t==='dark')document.documentElement.dataset.theme=t;else delete document.documentElement.dataset.theme;
 store.set('sc2-dash-theme',t);
 $('theme').innerHTML=t==='dark'?ICON.moon:t==='light'?ICON.sun:ICON.auto;
 $('theme').title='主题：'+({system:'跟随系统',light:'浅色',dark:'深色'}[t])+'（点击切换）';
}
$('theme').onclick=()=>{settings.theme={system:'light',light:'dark',dark:'system'}[settings.theme]||'system';saveSettings();applyTheme()};
function applyPause(){$('pause').innerHTML=state.paused?ICON.play:ICON.pause;$('pause').title=state.paused?'恢复刷新 (P)':'暂停刷新 (P)';renderConn()}
$('pause').onclick=()=>{state.paused=!state.paused;applyPause();if(!state.paused){poll();pollLive()}};
$('collapse').onclick=()=>{settings.collapsed=!settings.collapsed;saveSettings();$('layout').classList.toggle('collapsed',settings.collapsed)};
$('menu').onclick=e=>{e.stopPropagation();const open=$('sidebar').classList.toggle('open');$('menu').setAttribute('aria-expanded',open)};
document.addEventListener('click',e=>{if($('sidebar').classList.contains('open')&&!$('sidebar').contains(e.target))$('sidebar').classList.remove('open')});
$('search').oninput=renderSidebar;
$('preset-active').onclick=()=>selectOnly(state.runs.filter(r=>r.active).map(r=>r.name));
$('preset-algorithms').onclick=()=>selectOnly(ALGORITHMS.map(findRun).filter(Boolean).map(r=>r.name));
$('preset-clear').onclick=()=>selectOnly([]);
$('blank').onclick=e=>{if(e.target.closest('[data-action=active]'))$('preset-active').click()};
document.querySelectorAll('[data-tab]').forEach(b=>b.onclick=()=>{settings.tab=b.dataset.tab;saveSettings();remember();state.hover=null;render()});
document.querySelectorAll('.seg').forEach(seg=>seg.onclick=e=>{
 const b=e.target.closest('button');if(!b)return;const k=seg.dataset.setting,v=b.dataset.value;
 if(k==='view'){setView(v==='stages');return}
 if(settings[k]===v)return;settings[k]=v;if(k==='range'||k==='evaluationView')state.zoom=null;saveSettings();render();
});
$('axis').onchange=()=>{settings.axis=$('axis').value;state.zoom=null;saveSettings();render()};
$('smoothing').oninput=()=>{settings.smoothing=Number($('smoothing').value);saveSettings();renderToolbar();renderCharts()};
$('ci').onchange=()=>{settings.ci=$('ci').checked;saveSettings();renderToolbar();renderCharts()};
$('reset-zoom').onclick=()=>{state.zoom=null;renderToolbar();renderCharts()};
$('charts').addEventListener('click',e=>{const b=e.target.closest('[data-expand]');if(!b)return;const id=b.dataset.expand,i=settings.wide.indexOf(id);if(i<0)settings.wide.push(id);else settings.wide.splice(i,1);saveSettings();state.chartSig='';renderCharts()});
for(const id of ['table-body','live'])$(id).addEventListener('mouseover',e=>{const n=e.target.closest('[data-run]');focusRun(n&&!state.hidden.has(n.dataset.run)?n.dataset.run:null)});
for(const id of ['table-body','live'])$(id).addEventListener('mouseleave',()=>focusRun(null));
$('table-head').addEventListener('click',e=>{const th=e.target.closest('[data-sort]');if(!th||!th.dataset.sort)return;const k=th.dataset.sort;state.sort=state.sort.key===k?(state.sort.dir===-1?{key:k,dir:1}:{key:null,dir:-1}):{key:k,dir:-1};renderTable()});
document.addEventListener('click',e=>{const d=e.target.closest('[data-details]');if(d)showDetails(d.dataset.details)});
document.querySelectorAll('.section-head h2 button').forEach(b=>b.onclick=()=>{const sec=b.closest('.section'),k=sec.dataset.section,i=settings.closed.indexOf(k);if(i<0)settings.closed.push(k);else settings.closed.splice(i,1);saveSettings();const closed=settings.closed.includes(k);sec.classList.toggle('closed',closed);b.setAttribute('aria-expanded',!closed)});
$('close-details').onclick=()=>$('details').close();
$('details').addEventListener('click',e=>{if(e.target===$('details'))$('details').close()});
document.addEventListener('keydown',e=>{
 if(e.target.matches('input,select,textarea')){if(e.key==='Escape')e.target.blur();return}
 if(e.key==='/'){e.preventDefault();if(innerWidth<=980)$('sidebar').classList.add('open');$('search').focus()}
 else if(e.key==='p'||e.key==='P')$('pause').click();
 else if(e.key==='Escape'&&state.zoom){state.zoom=null;renderToolbar();renderCharts()}
});
addEventListener('scroll',()=>{$('toolbar-wrap').classList.toggle('stuck',$('toolbar-wrap').getBoundingClientRect().top<=document.querySelector('header').getBoundingClientRect().bottom+1);if(state.hover){state.hover=null;broadcast(null)}},{passive:true});
document.addEventListener('visibilitychange',()=>{if(!document.hidden&&!state.paused){poll();pollLive()}});

applyTheme();applyPause();$('layout').classList.toggle('collapsed',settings.collapsed);renderToolbar();
loadHeroPortraits();
loadRuns().then(()=>poll()).catch(error=>{state.error=error.message;renderConn();console.error(error)});
setInterval(pollLive,1000);
setInterval(()=>{if(!document.hidden)poll()},15000);
setInterval(()=>{if(!state.paused&&!document.hidden)loadRuns().catch(console.error)},30000);
setInterval(()=>{if(!state.paused)tickClocks();renderConn()},500);
