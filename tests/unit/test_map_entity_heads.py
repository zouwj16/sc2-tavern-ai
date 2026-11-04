"""Execute Galaxy head control/packing with instrumented arithmetic kernels.

This tests coordinates and pooling, not numerical neural-network inference.
"""
from pathlib import Path
import re
import pytest
from sc2shop.galaxy import Program,VM
from scripts.map_policy.entity.galaxy import heads


@pytest.mark.parametrize('width',[64,96,128])
def test_packed_pool_divisors_and_native_commit_coordinates(tmp_path,width):
    template=Path('scripts/map_policy/entity/heads.galaxy.in').read_text('utf8')
    names=re.findall(r'W5\("([^"]+)"\)',template)
    code=heads({'offsets':dict.fromkeys(names,0),'contract':{'token_width':width,'layers':2}})
    shim='''fixed[2][32000] n4_work;
int n4_count; int n4_selected; bool n4_failed; bool n4_cancelled;
fixed[644] captured;fixed[88] n4_logits;int tokenRows;
void N4Fail (string reason) { n4_failed=true; }
fixed N4Weight (int index) { return 0.0; }
fixed N4Gelu (fixed value) { return value; }
fixed N4Exp (fixed value) { return 1.0; }
fixed N4Log (fixed value) { return 0.0; }
void N4Linear (int source,int destination,int rows,int inputs,int outputs,int weights,int bias) {
    int i=0;
    if(inputs==644) { while(i<644) { captured[i]=n4_work[source][i]; i+=1; } }
    if(inputs==128 && outputs==128 && bias==-1) { tokenRows=rows; }
    i=0;while(i<rows*outputs) { n4_work[destination][i]=0.0; i+=1; }
}
void N4Norm (int source,int destination,int rows,int size,int gamma,int beta,bool gelu) {
    int i=0;while(i<rows*size) { n4_work[destination][i]=n4_work[source][i]; i+=1; }
}
'''
    shim=re.sub(r'\b(?:128|644)\b',lambda m:str(width if m[0]=='128' else 5*width+4),shim)
    path=tmp_path/'heads.galaxy';path.write_text(shim+code,encoding='utf8')
    vm=VM(Program(path),None);g=vm.globals;vm.call('N5ActionCoordinates')
    vm.overrides.update(IntToFixed=float,MaxF=max)
    g['n4_count']=3
    for original in range(32):g['n5_map'][original]=-1
    for packed,original in enumerate((0,1,15)):
        g['n5_map'][original]=packed;g['n5_original'][packed]=original
        g['n5_keyPresent'][packed]=True
        for i in range(width):g['n5_tokens'][packed][i]=(2,8,7)[packed]
    for action,expected in ((20,20),(63,85),(64,86)):
        for i in range(65):g['n5_mask'][i]=i==action
        vm.call('N5Heads')
        assert not g['n4_failed'] and g['n4_selected']==expected
        assert g['tokenRows']==1  # two unused entities still enter pooling
        assert g['captured'][0]==2
        assert g['captured'][width]==1
        assert g['captured'][3*width]==1
        assert g['captured'][5*width]==pytest.approx(1/8)
        assert g['captured'][5*width+2]==pytest.approx(1/7)
    for i in range(65):g['n5_mask'][i]=i in (0,20,27)
    vm.call('N5Heads')
    assert not g['n4_failed'] and g['tokenRows']==2  # sell/triple share one board token
    for i in range(65):g['n5_mask'][i]=i==21
    vm.call('N5Heads')
    assert g['n4_failed']  # an action may not point to a discarded token
