import random
import pytest
from sc2shop.galaxy import Program,VM
from scripts.map_policy.v4.compiled_dots import generate


@pytest.mark.parametrize('maximum',[16383,16384,32767,32768,65535])
def test_adaptive_dot_matches_unbounded_integer_reference(tmp_path,maximum):
    rng=random.Random(91)
    values=[rng.choice([-32767,32767,24000,-24000,123,-271,0]) for _ in range(3*128)]
    code,_=generate(values,{'probe.weight':0},{'probe.weight':[3,128]},adaptive_batches=True)
    path=tmp_path/'dot.galaxy'
    path.write_text('int[128] n4_input;int n4_inputMaximum;int n4_dotWhole;int n4_dotRemainder;\n'+code,'utf8')
    vm=VM(Program(path),None);g=vm.globals;g['n4_inputMaximum']=maximum
    inputs=[rng.randint(-maximum,maximum) for _ in range(128)];inputs[0]=maximum
    for i,x in enumerate(inputs):g['n4_input'][i]=x
    for row in range(3):
        bias=-1234+row*987
        assert vm.call('N4CompiledDot',row*128,128,bias)
        numerator=sum(a*b for a,b in zip(values[row*128:(row+1)*128],inputs))+bias*4096
        assert g['n4_dotWhole']*4096+g['n4_dotRemainder']==numerator
    assert 4*32767*16383<2**31 and 2*32767*32767<2**31 and 32767*65535<2**31


def test_static_larger_batches_guard_and_exact_signed_sums(tmp_path):
    values=[32767,-32767,20000,-20000]*32
    code,meta=generate(values,{'probe.weight':0},{'probe.weight':[1,128]},max_activation_raw=32767)
    assert meta['batch_weight_l1_bound']==65535
    path=tmp_path/'static.galaxy'
    path.write_text('int[128] n4_input;int n4_inputMaximum;int n4_dotWhole;int n4_dotRemainder;\n'+code,'utf8')
    vm=VM(Program(path),None);g=vm.globals
    for sign in (-1,1):
        inputs=[sign*32767*(1 if v>0 else -1) for v in values]
        for i,v in enumerate(inputs):g['n4_input'][i]=v
        g['n4_inputMaximum']=32767
        assert vm.call('N4CompiledDot',0,128,-4)
        assert g['n4_dotWhole']*4096+g['n4_dotRemainder']==sum(a*b for a,b in zip(values,inputs))-4*4096
    g['n4_inputMaximum']=32768
    assert not vm.call('N4CompiledDot',0,128,-4)
