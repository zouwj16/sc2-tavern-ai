"""Generated science cards have no static template/display entry."""
from types import SimpleNamespace
import numpy as np
import pytest
from sc2shop.gpu.evaluation import FullEvaluator
from sc2shop.rl.native_environment import NativeTrainingEnv


@pytest.mark.parametrize('rounds', [1, 5, 10, 15, 16, 18, 21])
def test_science_sample_with_zero_display_id_decodes_exact_power(rounds):
    native=NativeTrainingEnv(hero='科学球');native.reset(1)
    evaluator=SimpleNamespace(native=native)
    rows=np.zeros((1,rounds,56),np.float32);rows[:,:,2]=6
    final=rows[0,-1];final[0]=300
    for slot,value in enumerate((100,200)):
        final[8+slot]=value;final[16+slot]=-10;final[24+slot]=0
        final[40+slot]=3;final[48+slot]=1
    cases=[[1],[51],[8190]]
    result=FullEvaluator.decode(evaluator,cases,rows)[0]
    assert result['hero']=='科学球'
    assert result['final_card_power']['powers']=={'观察样本':300.}
    assert result['final_card_power']['shares']=={'观察样本':1.}
    assert len(result['rounds']) == rounds
    assert result['rounds'][rounds] == 300
    from sc2shop.rl.evaluation_metrics import evaluation_result
    published = evaluation_result([result], strict=True, expected_rounds=rounds)
    assert published['rounds'][str(rounds)]['mean'] == 300
