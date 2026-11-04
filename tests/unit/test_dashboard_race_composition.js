const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const source=fs.readFileSync('sc2shop/rl/dashboard_compare.js','utf8');
const container={innerHTML:'',style:{},classList:{toggle:()=>{}},querySelectorAll:()=>[],getBoundingClientRect:()=>({height:100}),setAttribute:()=>{}};
const row={hero:'A',score:100,latest:100,episodes:20,percent:100,rank:1};
const ranking={rows:[row],points:10};
const context=vm.createContext({document:{getElementById:()=>container},window:{scrollX:0,scrollY:0},
 settings:{tab:'heroes',evaluationView:'rolling',raceMode:'card'},state:{heroPortraits:null},
 evaluationSuite:()=> 'full',EVAL_VIEWS:{rolling:'滑窗10点'},color:()=> '#123',
 visibleTrajectories:()=>[{name:'run',evaluation_views:{rolling:{heroes:ranking,heroes_objective:{rows:[{...row,hero:'B',score:4321}],points:1}}}}]});
vm.runInContext(source.slice(source.indexOf('const $='),source.indexOf('function compact(')),context);
vm.runInContext(source.slice(source.indexOf('function renderRankings('),source.indexOf('function renderCardRankings(')),context);
context.renderRankings();
assert.match(container.innerHTML,/暂无种族数据/);
assert.ok(!container.innerHTML.includes('实测 0/10 点'));
assert.ok(!container.innerHTML.includes('hero-race-mix pending'));
row.race_shares_card=[.1,.2,.3,.4];row.race_points_card=1;
context.renderRankings();
assert.match(container.innerHTML,/已记录 1\/10 点/);
assert.match(container.innerHTML,/race-n" style="width:40%/);
assert.ok(!container.innerHTML.includes('暂无种族数据'));
context.settings.heroMetric='objective';
context.renderRankings();
assert.match(container.innerHTML,/综合得分 J/);
assert.match(container.innerHTML,/4,321/);
assert.match(container.innerHTML,/B头像/);
context.settings.heroMetric='power';
context.renderRankings();
assert.match(container.innerHTML,/第15回合战力/);
assert.match(container.innerHTML,/A头像/);
console.log('Missing race records are explicit; measured neutral and partial-window coverage remain distinct');
