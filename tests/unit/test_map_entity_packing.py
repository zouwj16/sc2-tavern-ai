"""Signed int16 weight pairs survive Galaxy integer sign extension and page edges."""
from sc2shop.galaxy import Program,VM
from scripts.map_policy.entity.fixture_runtime import packed_weight_reader
from scripts.map_policy.entity.packed_dot import source as packed_dot


def test_packed_weights_sign_pages_and_odd_tail(tmp_path):
    count=8195
    values=[(-32768,-1,0,32767)[i%4] for i in range(count)]
    source='int[2][4096] n4_weights;bool failed;void N4Fail(string reason) { failed=true; }\n'+packed_weight_reader(count)
    path=tmp_path/'packing.galaxy';path.write_text(source,encoding='utf8')
    vm=VM(Program(path),None)
    for i in range(0,count,2):
        word=values[i]+32768
        if i+1<count:word|=(values[i+1]+32768)<<16
        if word>=2**31:word-=2**32
        vm.globals['n4_weights'][i//8192][(i//2)%4096]=word
    assert [vm.call('N4WeightRaw',i) for i in range(count)]==values
    assert not vm.globals['failed']
    vm.call('N4WeightRaw',count)
    assert vm.globals['failed']


def test_paired_dot_preserves_chunk_arithmetic_and_bounds(tmp_path):
    count=8223
    values=[(-127,45,-1,83,0)[i%5] for i in range(count)]
    shim='''int[2][4096] n4_weights;int[644] n4_input;int n4_inputMaximum;
int n4_chunk;int n4_dotWhole;int n4_dotRemainder;bool failed;
void N4Fail(string reason) { failed=true; }
bool N4CompiledDot(int offset,int count,int bias) { return false; }
'''
    path=tmp_path/'dot.galaxy';path.write_text(shim+packed_weight_reader(count)+packed_dot(count),encoding='utf8')
    vm=VM(Program(path),None);vm.overrides['MinI']=min;g=vm.globals
    for i in range(0,count,2):
        word=values[i]+32768
        if i+1<count:word|=(values[i+1]+32768)<<16
        if word>=2**31:word-=2**32
        g['n4_weights'][i//8192][(i//2)%4096]=word
    for maximum in (65535,500001):
        for chunk in (1,3,8,17):
            for offset in (0,1,8185,8192):
                length=23
                inputs=[(-1 if i%2 else 1)*(maximum-i*13) for i in range(length)]
                for i,value in enumerate(inputs):g['n4_input'][i]=value
                g['n4_inputMaximum']=maximum;g['n4_chunk']=chunk
                vm.call('N4DotParts',offset,length,-23)
                # Whole/remainder decomposition may differ in the slow path;
                # the signed integer numerator must be exactly identical.
                expected=-23*4096+sum(x*w for x,w in zip(inputs,values[offset:offset+length]))
                assert g['n4_dotWhole']*4096+g['n4_dotRemainder']==expected
                assert not g['failed']
    vm.call('N4DotParts',count-1,2,0)
    assert g['failed']
