from types import SimpleNamespace
import torch
from sc2shop.native.state import Unit
from sc2shop.rl.unit_composition import measure, statistics, PROTOCOL
from sc2shop.gpu.evaluation import FullEvaluator
from sc2shop.rl.dashboard_rankings import unit_rankings


def test_native_composition_preserves_type_and_excludes_phantoms():
    env=SimpleNamespace(state=SimpleNamespace(hero='王虫', board=[None,
        SimpleNamespace(units=[Unit('Marine'),Unit('Marine'),Unit('Ultralisk'),Unit('Marine',True)])],
        temporary_units=[Unit('Marine'),Unit('Viper')]))
    assert measure(env)=={'Marine':3,'Ultralisk':1,'Viper':1}
    env.state.hero='斯旺'
    assert measure(env)=={'Marine':2,'Ultralisk':1}


def test_gpu_histogram_masks_stale_slots_and_inactive_temporary_units():
    state=torch.zeros((2,8192),dtype=torch.uint8)
    ints=state.view(torch.int32);shorts=state.view(torch.int16)
    layout={'World':{'board':64,'hero':0,'temporary_count':4,'temporary_units':4000},
            'Card':{'size':432,'present':0,'unit_count':4,'units':12}}
    ints[:,0]=torch.tensor([56,35]);ints[:,1]=2
    offset=64+432
    ints[:,offset//4]=1;ints[:,(offset+4)//4]=3
    shorts[:,(offset+12)//2:(offset+12)//2+4]=torch.tensor([1,1,2,-1])
    # Inactive cards and array tails contain invalid/stale IDs.
    shorts[:,(64+864+12)//2]=-1
    shorts[:,2000:2003]=torch.tensor([3,1,-1])
    evaluator=SimpleNamespace(device=SimpleNamespace(state=state),inspector=SimpleNamespace(layout=layout,units={1:'Marine',2:'Ultralisk',3:'Viper'}))
    assert FullEvaluator.final_unit_compositions(evaluator)==[
        {'Marine':3,'Ultralisk':1,'Viper':1},{'Marine':2,'Ultralisk':1}]


def test_composition_statistics_and_weighted_rankings_do_not_fill_missing_history():
    stats=statistics([{'final_unit_composition':{'Marine':2}}, {'final_unit_composition':{'Ultralisk':1}}])
    assert stats['counts']=={'Marine':1.,'Ultralisk':.5}
    assert stats['shares']=={'Marine':2/3,'Ultralisk':1/3}
    assert statistics([{}, {'final_unit_composition':{}}])=={}
    assert statistics([{'final_unit_composition':{'Marine':True}}])=={}
    def point(update, composition=None):
        p=dict(source_run='r',suite='full',status='complete',suite_id='s',update=update,steps=update,
               hero_power_statistics={'斯旺':dict(n=2,mean=100.)})
        if composition is not None:p['unit_composition_statistics']=composition
        return p
    newer=dict(protocol=PROTOCOL,n=2,counts={'Ultralisk':3.})
    result=unit_rankings([point(1),point(2,stats),point(3,newer)],['r'],['斯旺'])['full']
    assert result['points']==2 and result['missing_points']==1
    assert result['rows'][0]['unit']=='Ultralisk'
    assert abs(sum(r['share'] for r in result['rows'])-1)<1e-12
    assert result['rows'][1]['count']>0
