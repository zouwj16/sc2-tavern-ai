const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const source=fs.readFileSync('sc2shop/rl/dashboard_compare.js','utf8');
let saved=null,renders=0;
const state={runs:[{name:'old'},{name:'new',members:['old','new']},{name:'other'}],slot:{new:0,other:1},colorMemory:{},customColors:{},selected:new Set(['new'])};
const context=vm.createContext({state,store:{set:(key,value)=>{saved=JSON.parse(JSON.stringify(value))}},
 render:()=>renders++,$:()=>({querySelectorAll:()=>[]}),document:{documentElement:{}},
 getComputedStyle:()=>({getPropertyValue:()=> '#123456'})});
vm.runInContext(source.slice(source.indexOf('const validColor='),source.indexOf('/* ---------- selection & URL'))+'\nthis.color=color;',context);
assert.equal(context.color('new'),'var(--s1)');
context.setRunColor('new','#AB12CD');
assert.equal(context.color('new'),'#ab12cd');assert.equal(context.pickerColor('new'),'#ab12cd');
assert.deepEqual(saved,{new:'#ab12cd'});assert.deepEqual([...state.selected],['new']);assert.equal(renders,1);
state.customColors=JSON.parse(JSON.stringify(saved));state.slot.new=7;
assert.equal(context.color('new'),'#ab12cd');
context.setRunColor('new','url(untrusted)');context.setRunColor('missing','#ff0000');assert.equal(renders,1);
state.customColors={old:'#00ff00'};
assert.equal(context.color('new'),'#00ff00');assert.equal(context.color('other'),'var(--s2)');
context.setRunColor('new','#334455');assert.equal(context.color('old'),'#00ff00');assert.equal(context.color('new'),'#334455');
console.log('Custom colors persist, override automatic slots, inherit on continuation, and preserve selection');
const inheritedState={runs:[{name:'next',members:['old','next']}],selected:new Set(['next']),colorMemory:{old:4},slot:{}};
const inheritedContext=vm.createContext({state:inheritedState,PINNED:[],SLOTS:8,isNum:Number.isFinite,store:{set:()=>{}}});
vm.runInContext(source.slice(source.indexOf('function assignColors(){'),source.indexOf('const validColor=')),inheritedContext);
inheritedContext.assignColors();assert.equal(inheritedState.slot.next,4);
console.log('Automatic color slots inherit across continuation before assigning new colors');
