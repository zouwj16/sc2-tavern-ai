from types import SimpleNamespace
import pytest
from scripts.map_policy.entity.bindings import scalar_queries,vocabulary


def test_scalar_order_includes_zero_slots_and_resolves_semantic_ids():
    tables=SimpleNamespace(players={'gv_部署卡牌模板索引':0,'gv_locked':1},
        positions={'gv_first':0,'gv_second':2},arrays={'position_defaults':[0]*5})
    source='int[17] gv_deploy;\nbool[17] gv_locked;\nint[17][2] gv_first;\nfixed[17][3] gv_second;\n'
    code,bindings=scalar_queries(tables,{'gv_deploy':'gv_部署卡牌模板索引'},source)
    assert [b['feature'] for b in bindings]==list(range(16,23))
    assert 'N4ModelTemplate(gv_deploy[player])' in code
    assert 'BoolToInt(gv_locked[player])' in code
    assert 'n5_features[20]=N5NormalizeFixed(gv_second[player][0]);' in code
    with pytest.raises(ValueError,match='Missing native scalar'):
        scalar_queries(tables,{},source)


def test_vocabulary_rejects_coordinate_drift_instead_of_resorting():
    tables=SimpleNamespace(arrays={'policy_unit_ids':[0,3,9]},units={'Marine':9,'Viper':3})
    assert vocabulary(tables,{'count_unit_ids':[0,3,9]})[1]['unit']=='Viper'
    with pytest.raises(ValueError,match='coordinates'):
        vocabulary(tables,{'count_unit_ids':[0,9,3]})
