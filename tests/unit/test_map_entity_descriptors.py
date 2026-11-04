"""Actual Galaxy reduction handles signs, fp16 boundaries and 200-unit bounds."""
import numpy as np
import pytest
from sc2shop.galaxy import Program,VM
from scripts.map_policy.entity.descriptors import runtime,encode


def test_descriptor_averages_and_empty_slots(tmp_path):
    path=tmp_path/'descriptors.galaxy'
    path.write_text('int[7][241] n5_counts;fixed[1359] n5_features;\n'+runtime(),encoding='utf8')
    vm=VM(Program(path),None);g=vm.globals
    vm.overrides.update(AbsI=abs,N4FromRaw=lambda value:value/4096)
    pairs=[(1.3122365,-1.142838),(1.,-1.),(.5,.50048828125),(.25,.250244140625),
           (1/4096,0.),(-1/4096,0.),(.0001220703125,.0001220703125)]
    for first,second in pairs:
        for a,b in ((1,1),(199,1),(1,199),(0,0)):
            g['n5_counts'][0][1]=a;g['n5_counts'][0][2]=b
            for column in range(32):
                g['n5_descriptorWeights'][1][column]=round(first*(1<<24))
                g['n5_descriptorWeights'][2][column]=round(second*(1<<24))
            vm.call('N5ReadNativeDescriptors')
            expected=round(float(np.float16((first*a+second*b)/(a+b) if a+b else 0))*4096)/4096
            assert g['n5_features'][1135]==expected
            assert g['n5_features'][1167]==0


def test_descriptor_source_bounds_and_explicit_artifact():
    a=np.zeros((241,32),np.float32);a[1,0]=1.25
    code,report=encode(a,list(range(241)))
    assert 'n5_descriptorWeights[1][0]=20971520;' in code
    assert report['storage']=='paired weight Mod'
    a[1,0]=2.
    with pytest.raises(ValueError,match='bounds'):encode(a,list(range(241)))
