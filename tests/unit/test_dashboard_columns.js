const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const source=fs.readFileSync('sc2shop/rl/dashboard_compare.js','utf8'),context=vm.createContext({atob});
vm.runInContext(source.slice(source.indexOf('const historyCache='),source.indexOf('const visibleTrajectories=')),context);
const numbers=[-0,0,Number.MIN_VALUE,Number.MAX_VALUE,NaN],bytes=Buffer.alloc(numbers.length*8);
numbers.forEach((value,index)=>bytes.writeDoubleLE(value,index*8));
const shuffled=Buffer.alloc(bytes.length);
for(let byte=0;byte<8;byte++)for(let i=0;i<numbers.length;i++)shuffled[byte*numbers.length+i]=bytes[i*8+byte];
const table={count:5,columns:['update','alias','value','flag','category','sparse'],values:[
 [1,2,3,4,5],{ref:0},{f64:shuffled.toString('base64')},{constant:false},
 {dictionary:['甲','乙',null],indices:[0,1,2,0,1]},{at:[2,4],values:[[3.14],[]]}]};
const rows=context.decodeTable(table);
for(let i=0;i<rows.length;i++){
 assert.equal(rows[i].update,i+1);assert.equal(rows[i].alias,i+1);assert.equal(rows[i].flag,false);
 if(i<4)assert.ok(Object.is(rows[i].value,numbers[i]));else assert.ok(!('value'in rows[i]));
}
assert.equal(rows[0].category,'甲');assert.ok(!('category'in rows[2]));
assert.deepEqual(Array.from(rows[2].sparse),[3.14]);assert.deepEqual(Array.from(rows[4].sparse),[]);
for(const invalid of [{ref:0},{f64:'AA=='},{at:[2,1],values:[3,4]},
 {dictionary:['x'],indices:[0,0,1,0,0]},[1,2]]){
 assert.throws(()=>context.decodeTable({count:5,columns:['test'],values:[invalid]}));
}
assert.throws(()=>context.decodeTable({count:1,columns:['__proto__.polluted'],values:[[true]]}));
assert.equal({}.polluted,undefined);
console.log('Lossless numeric bits, missing values, aliases, sparse/dictionary columns and validation passed.');
