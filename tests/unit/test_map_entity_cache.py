"""Exact cache keys, eviction, reset, cancellation and encoder reuse."""
import math
from pathlib import Path
import re
from sc2shop.galaxy import Program,VM
from scripts.map_policy.entity.galaxy import cache,encoder


def machine(tmp_path,with_encoder=False):
    code='''fixed[2][32000] n4_work;bool n4_failed;bool n4_cancelled;
int n4_count;int[32] n5_map;int[32] n5_original;fixed[32][128] n5_tokens;bool[65] n5_mask;
int[32][384] n5_qkv;
bool[32] n5_keyPresent;
int N5LayerOffset(int layer,int field) { return field; }
void N4Norm(int source,int destination,int rows,int width,int gamma,int beta,bool gelu) {
    int i=0;while(i<rows*width) { n4_work[destination][i]=n4_work[source][i];i+=1; }
}
void N4Fail(string reason) { n4_failed=true; }
void N4Linear(int source,int destination,int rows,int inputs,int outputs,int weights,int bias) {
    int i=0;while(i<rows*outputs) { n4_work[destination][i]=0.0;i+=1; }
}
'''
    if with_encoder:
        template=Path('scripts/map_policy/entity/encoder.galaxy.in').read_text('utf8')
        offsets={name:0 for name in re.findall(r'W5\("([^"]+)"\)',template)}
        code+=encoder({'offsets':offsets,'contract':dict(global_features=390,features=1359,heroes=49,templates=59)})
    else:code+='fixed[1359] n5_features;int[59] n5_templates;int[7][241] n5_counts;int[20] n5_menuUnits;'
    path=tmp_path/'cache.galaxy';path.write_text(code+cache(),encoding='utf8')
    vm=VM(Program(path),None);table={}
    vm.overrides.update(IntToString=str,N4Raw=lambda value:round(value*4096),
        DataTableGetInt=lambda global_,key:table.get(key,0),
        DataTableSetInt=lambda global_,key,value:table.__setitem__(key,value),
        DataTableValueRemove=lambda global_,key:table.pop(key,None),
        IntToFixed=float,FixedToInt=int,MaxI=max,N4Exp=math.exp,
        N4LogInt=math.log1p,N4Tanh=math.tanh,N4Weight=lambda index:0.)
    return vm,table


def test_cache_dependencies_eviction_and_reset(tmp_path):
    vm,table=machine(tmp_path);g=vm.globals
    # Every independent encoder dependency changes the exact key.
    for original,edits in ((0,[('n5_features',i) for i in range(390)]),
        (15,[('n5_features',390+i) for i in range(95)]+[('n5_features',1135+i) for i in range(32)]+[('n5_templates',14)]+[('n5_templates',31+i) for i in range(4)]),
        (22,[('n5_features',1055+i) for i in range(8)]+[('n5_templates',21),('n5_menuUnits',0),('n5_menuUnits',1)])):
        key=vm.call('N5TokenKey',original)
        for name,index in edits:
            g[name][index]=1
            assert vm.call('N5TokenKey',original)!=key,(original,name,index)
            g[name][index]=0
    key=vm.call('N5TokenKey',15)
    for index in (1,127,240):
        g['n5_counts'][0][index]=1;assert vm.call('N5TokenKey',15)!=key
        g['n5_counts'][0][index]=0
    g['n5_templates'][31]=76;g['n5_templates'][32]=154
    key=vm.call('N5TokenKey',15)
    g['n5_templates'][31]=154;g['n5_templates'][32]=76
    assert vm.call('N5TokenKey',15)!=key
    for identity in range(1,131):
        g['n5_templates'][0]=identity
        assert not vm.call('N5CacheFetch',1)
        g['n4_work'][0][0]=identity/4096
        vm.call('N5CacheStore')
        assert vm.call('N5CacheFetch',1)
        assert g['n4_work'][0][0]==identity/4096
    assert len(table)==128
    g['n5_templates'][0]=1;assert not vm.call('N5CacheFetch',1)
    g['n4_cancelled']=True;vm.call('N5CacheStore');assert len(table)==128
    assert not vm.call('N5CacheFetch',1)
    vm.call('N5ResetCaches');assert not table and g['n5_cacheHits']==0


def test_encoder_reuses_unchanged_tokens_and_invalidates_changed_board(tmp_path):
    vm,table=machine(tmp_path,True);g=vm.globals
    g['n5_features'][390]=1;g['n5_templates'][0]=17;g['n5_mask'][53]=True
    vm.call('N5Encode');assert g['n5_cacheMisses']==4 and g['n5_cacheHits']==0
    vm.call('N5Encode');assert g['n5_cacheMisses']==4 and g['n5_cacheHits']==4
    g['n5_counts'][0][7]=1
    vm.call('N5Encode');assert g['n5_cacheMisses']==5 and g['n5_cacheHits']==7
    # Menu legal presence changes token membership even with all-zero features.
    g['n5_mask'][53]=False
    vm.call('N5Encode');assert g['n4_count']==3 and g['n5_map'][22]==-1


def test_first_qkv_partial_hits_and_evicted_generation(tmp_path):
    vm,table=machine(tmp_path);g=vm.globals;g['n4_count']=2;calls=[]
    for row in range(2):
        g['n5_templates'][row]=row+1
        assert not vm.call('N5CacheFetch',row+1)
        vm.call('N5CacheStore')
        g['n5_tokenCacheSlot'][row]=g['n5_cacheSlot']
        g['n5_tokenCacheGeneration'][row]=g['n5_cacheGeneration'][g['n5_cacheSlot']]
        for i in range(128):g['n5_tokens'][row][i]=(row+1)/4096
    def linear(source,destination,rows,inputs,outputs,weight,bias):
        calls.append(rows)
        saved=[[g['n4_work'][source][r*inputs+i] for i in range(inputs)] for r in range(rows)]
        for r in range(rows):
            for i in range(outputs):g['n4_work'][destination][r*outputs+i]=saved[r][i%inputs]+i/4096
    vm.overrides['N4Linear']=linear
    vm.call('N5FirstQKV');assert calls==[2] and g['n5_qkvMisses']==2
    assert g['n5_qkv'][0][0]==1 and g['n5_qkv'][1][383]==385
    vm.call('N5FirstQKV');assert calls==[2] and g['n5_qkvHits']==2
    slot=g['n5_tokenCacheSlot'][1]
    g['n5_cacheGeneration'][slot]+=1
    g['n5_tokens'][1][0]=9/4096
    vm.call('N5FirstQKV');assert calls==[2,1] and g['n5_qkvHits']==3
    assert g['n5_qkv'][1][0]==9 and g['n5_cacheQKV'][slot][0]==2
    g['n5_cacheEnabled']=False
    vm.call('N5FirstQKV');assert calls==[2,1,2]
