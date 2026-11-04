"""Terminal counts survive native/GPU reporting and compact chart transport."""
from types import SimpleNamespace
import numpy as np
import torch
from sc2shop.gpu.evaluation import FullEvaluator
from sc2shop.rl.evaluation_metrics import final_unit_count,unit_count_statistics,aggregate
from sc2shop.rl.dashboard_transport import evaluation_rows
from sc2shop.native.state import Unit


def test_native_counts_real_entries_and_active_reinforcements_not_supply():
    env=SimpleNamespace(state=SimpleNamespace(hero='王虫',board=[None,
        SimpleNamespace(units=[Unit('Ultralisk'),Unit('Pylon'),Unit('Marine',True)]),None],
        temporary_units=[Unit('Marine'),Unit('Marine',True)]))
    assert final_unit_count(env)==3
    env.state.hero='斯旺'
    assert final_unit_count(env)==2


def test_device_gather_ignores_retired_cards_and_counts_only_active_temporary_army():
    state=torch.zeros((3,512),dtype=torch.uint8);values=state.view(torch.int32)
    layout={'World':{'board':64,'hero':0,'temporary_count':4},'Card':{'size':32,'present':0,'unit_count':4}}
    values[:,0]=torch.tensor([56,35,39]);values[:,1]=torch.tensor([10,99,4])
    for slot,count,present in [(1,100,1),(2,200,1),(3,199,0)]:
        values[:,(64+slot*32)//4]=present;values[:,(64+slot*32+4)//4]=count
    evaluator=SimpleNamespace(device=SimpleNamespace(state=state),inspector=SimpleNamespace(layout=layout))
    np.testing.assert_array_equal(FullEvaluator.final_unit_counts(evaluator),[310,300,304])


def test_aggregation_and_transport_preserve_counts_and_missing_is_not_zero():
    episodes=[{'final_unit_count':0},{'final_unit_count':200}]
    measured=aggregate(episodes)['final_unit_count_statistics']
    assert measured['mean']==100 and measured['n']==2
    rows=evaluation_rows([dict(update=0,status='complete',suite='full',final_unit_count_statistics=measured)])
    assert rows[0]['final_unit_count_statistics']['mean']==100
    for old in ([{}],[{'final_unit_count':0},{}],[{'final_unit_count':True}]):
        assert unit_count_statistics(old)=={}
