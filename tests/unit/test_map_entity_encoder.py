"""Packing/lookup coordinates through the actual Galaxy encoder control flow."""
from pathlib import Path
import math
import re
import pytest
from sc2shop.galaxy import Program,VM
from scripts.map_policy.entity.galaxy import encoder


@pytest.mark.parametrize('round_number', [1,14,15,16,18,100])
def test_exact_roles_empty_rows_and_zero_kind_menu(tmp_path,round_number):
    template=Path('scripts/map_policy/entity/encoder.galaxy.in').read_text('utf8')
    names=list(dict.fromkeys(re.findall(r'W5\("([^"]+)"\)',template)))
    offsets={name:i*1000000 for i,name in enumerate(names)}
    shim='''fixed[2][32000] n4_work;int n4_count;bool n4_failed;bool n4_cancelled;
int[32] n5_original;int[32] n5_map;fixed[32][128] n5_tokens;bool[65] n5_mask;bool[32] n5_keyPresent;
void N4Fail (string reason) { n4_failed=true; }
bool N5CacheFetch (int original) { return false; }
void N5CacheStore () {}
int[32] n5_tokenCacheSlot;int[32] n5_tokenCacheGeneration;
int n5_cacheSlot=-1;int[128] n5_cacheGeneration;
void N4Linear (int source,int destination,int rows,int inputs,int outputs,int weights,int bias) {
    int i=0;while(i<rows*outputs) { n4_work[destination][i]=0.0;i+=1; }
}
'''
    contract=dict(global_features=390,features=1359,heroes=49,templates=59)
    path=tmp_path/'encoder.galaxy';path.write_text(shim+encoder({'offsets':offsets,'contract':contract}),encoding='utf8')
    vm=VM(Program(path),None);access=[]
    vm.overrides.update(IntToFixed=float,FixedToInt=int,MaxI=max,N4Exp=math.exp,
                        N4LogInt=math.log1p,N4Tanh=math.tanh,
                        N4Weight=lambda index:access.append(index) or 0.)
    g=vm.globals
    g['n5_features'][0]=math.log1p(round_number)/5
    cached_rounds=[]
    vm.overrides['N5CacheFetch']=lambda original: cached_rounds.append(g['n5_features'][0]) or False
    g['n5_features'][1]=math.log1p(49)/5
    g['n5_features'][339]=math.log1p(19)/5
    g['n5_templates'][0]=17
    g['n5_features'][390]=math.log(2)/5
    g['n5_templates'][14]=146
    for i,value in enumerate((146,146,76,0)):g['n5_templates'][31+i]=value
    g['n5_counts'][0][1]=3
    g['n5_mask'][53]=True  # kind 0 and all-zero row remains a legal menu token
    vm.call('N5Encode')
    assert g['n5_features'][0]==pytest.approx(math.log1p(min(round_number,15))/5)
    assert cached_rounds[0]==g['n5_features'][0]
    assert not g['n4_failed']
    assert g['n4_count']==4
    assert [g['n5_original'][i] for i in range(4)]==[0,1,15,22]
    assert g['n5_map'][2]==-1 and g['n5_map'][16]==-1
    for i,value in enumerate((146,146,76,0)):
        assert offsets[f'board.role{i}']+value*128 in access
    assert offsets['context.hero']+49*128 in access
    assert offsets['context.purpose']+19*128 in access
