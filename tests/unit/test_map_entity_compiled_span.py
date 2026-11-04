from sc2shop.galaxy import Program,VM
from scripts.map_policy.v4.compiled_dots import generate
from scripts.map_policy.entity.compiled_span import generate as span
from scripts.map_policy.entity.compiled_span import flatten_input
import pytest


@pytest.mark.parametrize('flat',[False,True])
def test_span_signed_bias_partial_slice_and_large_activation_fallback(tmp_path,flat):
    values=[4096,-2048,1024,-17,2031,-3099,1,0,-1,8000,9000,-7000,123,-321,17,-5]
    compiled,meta=generate(values,{'probe.weight':0},{'probe.weight':[4,3]})
    if flat:compiled=flatten_input(compiled)
    code='''int[16] weights;int[3] n4_input;int n4_inputMaximum;
int n4_dotWhole;int n4_dotRemainder;int n4_start;int n4_end;
int n4_biasOffset;int n4_weightOffset;int n4_inputSize;int n4_outputSize;
int n4_destination;int n4_row;bool n4_failed;fixed[2][16] n4_work;
int N4WeightRaw(int i) { return weights[i]; }
fixed N4FromRaw(int x) { return IntToFixed(x)/4096.0; }
int N4Finish(int whole,int remainder) {
    whole+=remainder/4096;remainder%=4096;
    if(remainder<0) {whole-=1;remainder+=4096;}
    if(remainder>2048 || (remainder==2048 && whole>=0)) {whole+=1;}
    return whole;
}
'''+compiled+span(compiled,meta)
    p=tmp_path/'span.galaxy';p.write_text(code,'utf8');vm=VM(Program(p),None);g=vm.globals
    vm.overrides['IntToFixed']=float
    for i,v in enumerate(values):g['weights'][i]=v
    g['n4_inputSize']=3;g['n4_outputSize']=4;g['n4_biasOffset']=12;g['n4_start']=1;g['n4_end']=4
    for inputs in ([12345,-4096,2048],[-32768,65535,-23456]):
        for i,v in enumerate(inputs):g['n4_input'][i]=v
        if flat:vm.call('N5LoadCompiledInput',3)
        g['n4_inputMaximum']=max(map(abs,inputs));g['n4_work'][0][0]=99
        expected=[]
        for row in range(1,4):
            assert vm.call('N4CompiledDot',row*3,3,values[12+row])
            expected.append(vm.call('N4Finish',g['n4_dotWhole'],g['n4_dotRemainder'])/4096)
            numerator=sum(values[row*3+i]*inputs[i] for i in range(3))+values[12+row]*4096
            exact=((numerator+2048)//4096 if numerator>=0 else -((-numerator+2048)//4096))/4096
            assert expected[-1]==exact
        assert vm.call('N5CompiledSpan')
        assert [g['n4_work'][0][i] for i in range(1,4)]==expected
        assert g['n4_work'][0][0]==99
    g['n4_inputMaximum']=65536
    assert not vm.call('N5CompiledSpan')
    g['n4_inputMaximum']=1;g['n4_weightOffset']=99
    assert not vm.call('N5CompiledSpan')
