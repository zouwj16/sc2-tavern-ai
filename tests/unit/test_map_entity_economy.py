from pathlib import Path
import numpy as np
import pytest
from sc2shop.galaxy import Program,VM
from scripts.map_policy.entity.economy import encode
from sc2shop.gpu.tables import compile_tables


def test_exact_count_sum_matches_ordered_float32_sum(tmp_path):
    table=compile_tables().arrays['unit_values'][:,0]
    ids=np.concatenate(([0],np.flatnonzero(table)[0:240]))
    code,report=encode(table,ids)
    assert report['exact_float32_sum']
    text='''int[7][241] n5_counts;int[7][95] n5_boardRaw;
bool[7] n5_boardGuard;bool[7] n5_boardDark;fixed[1359] n5_features;
'''+Path('scripts/map_policy/entity/native_economy.galaxy.in').read_text('utf8')+code
    path=tmp_path/'economic.galaxy';path.write_text(text,encoding='utf8')
    vm=VM(Program(path),None);vm.overrides.update(N5NormalizeInt=lambda v:v,BoolToInt=int)
    vm.call('N5EconomicRegistry');g=vm.globals;rng=np.random.default_rng(471)
    expected=[]
    for row in range(7):
        units=rng.integers(1,241,200 if row else 0)
        counts=np.bincount(units,minlength=241)
        g['n5_boardRaw'][row][0]=int(row!=0)
        for i,n in enumerate(counts):g['n5_counts'][row][i]=int(n)
        total=np.float32(0)
        for i in units:total=np.float32(total+table[ids[i]])
        expected.append(int(total))
        g['n5_boardGuard'][row]=row%2==1;g['n5_boardDark'][row]=row%3==1
    vm.call('N5ReadNativeBoardEconomy')
    assert [g['n5_features'][i] for i in range(347,354)]==expected
    assert [g['n5_features'][i] for i in range(370,377)]==[int(i%2==1) for i in range(7)]
    assert [g['n5_features'][i] for i in range(377,384)]==[int(i%3==1) for i in range(7)]


@pytest.mark.parametrize('bad',[0.5,-1.,100000.,float('nan')])
def test_rejects_tables_without_exact_sum_proof(bad):
    values=np.arange(241,dtype=np.float32);values[1]=bad
    with pytest.raises(ValueError):encode(values,list(range(241)))
