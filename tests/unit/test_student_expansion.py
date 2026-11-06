import pytest
import torch
from sc2shop.gpu.student_expansion import expand
from sc2shop.gpu.structured_policy import make_policy

KIND='entity-heromem-rewardids-roleids-rich-countdense-menuvocab-legacy-2'

def build(architecture):
    return make_policy(1378,244,256,architecture['kind'][4:],128,64,
                       ffn_width=architecture['ffn_width'],policy_units=244)

def source_and_inputs():
    torch.manual_seed(19);torch.set_num_threads(2)
    architecture=dict(kind='gpu-'+KIND,features=1378,width=256,token_width=128,hero_count=64,ffn_width=128)
    model=build(architecture)
    features=torch.rand(4,1378)*.1
    features[:,1]=torch.log1p(torch.tensor([1.,20.,37.,63.]))/5
    features[:,1074:1154]=0
    templates=torch.zeros(4,1019,dtype=torch.long);templates[:,:59]=torch.randint(1,301,(4,59))
    templates[:,459:1004]=torch.randint(0,3,(4,545))
    units=torch.randint(0,3,(4,7*244+20));mask=torch.ones(4,65,dtype=torch.bool)
    return model,dict(model=model.state_dict(),architecture=architecture),(features,templates,units,mask)

@pytest.mark.parametrize('options',[{'hero_film':True},{'ffn_width':256},{'layers':3},
                                   {'hero_film':True,'ffn_width':256,'layers':3}])
def test_expansion_preserves_initial_outputs_and_source(options):
    base,saved,inputs=source_and_inputs();original={k:v.clone() for k,v in saved['model'].items()}
    expanded,receipt=expand(saved,**options);new=build(expanded['architecture']);new.load_state_dict(expanded['model'],strict=True)
    with torch.no_grad():
        for expected,actual in zip(base(*inputs),new(*inputs)):
            torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-5)
    assert all(torch.equal(v,saved['model'][k]) for k,v in original.items())
    assert set(expanded)=={'model','architecture'} and not receipt['training_performed']
    assert expanded['architecture']['parameters']>sum(p.numel() for p in base.parameters())
    if options.get('hero_film'):
        logits,value=new(*inputs);(logits[:,0].mean()+value.square().mean()).backward()
        assert new.film.weight.grad.abs().sum()>0

def test_shrinking_is_rejected():
    _,saved,_=source_and_inputs()
    with pytest.raises(ValueError):expand(saved,ffn_width=64)
    with pytest.raises(ValueError):expand(saved,layers=1)
