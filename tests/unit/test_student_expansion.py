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

@pytest.mark.parametrize('options',[{'hero_film':True},{'hero_heads':True},{'ffn_width':256},{'layers':3},
                                   {'hero_film_table':True},{'hero_film_table':True,'layers':3},
                                   {'layers':4},{'hero_film':True,'layers':3},{'ffn_width':256,'layers':3},
                                   {'ffn_width':256,'ffn_initialization':'zero'},
                                   {'residual_value':True},
                                   {'layers':4,'hero_heads':True,'hero_film_table':True,'residual_value':True},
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
    if options.get('hero_film_table'):
        logits,value=new(*inputs);(logits*torch.arange(65)).mean().backward()
        assert new.film_table.weight.grad[[1,20,37,63]].abs().sum()>0
        assert new.film_table.weight.grad[2].abs().sum()==0


def test_hero_head_changes_are_isolated_and_trainable():
    base,saved,inputs=source_and_inputs()
    expanded,_=expand(saved,hero_heads=True)
    new=build(expanded['architecture']);new.load_state_dict(expanded['model'])
    logits,_=new(*inputs);(logits*torch.arange(65)).mean().backward()
    for head in (new.hero_kind,new.hero_local):
        assert head.weight.grad[[1,20,37,63]].abs().sum()>0
        assert head.weight.grad[2].abs().sum()==0
    with torch.no_grad():
        new.hero_kind.weight[1].normal_(0,.1)
        new.hero_local.weight[1].normal_(0,.1)
        expected,_=base(*inputs);actual,_=new(*inputs)
        torch.testing.assert_close(actual[1:],expected[1:])
        assert not torch.allclose(actual[0],expected[0])

def test_shrinking_is_rejected():
    _,saved,_=source_and_inputs()
    with pytest.raises(ValueError):expand(saved,ffn_width=64)
    with pytest.raises(ValueError):expand(saved,layers=1)
    with pytest.raises(ValueError):expand(saved,ffn_initialization='unknown')


def test_zero_extension_learns_new_features_without_duplicate_units():
    _,saved,inputs=source_and_inputs()
    expanded,_=expand(saved,ffn_width=256,ffn_initialization='zero')
    new=build(expanded['architecture']);new.load_state_dict(expanded['model'])
    for layer in new.relations:
        assert not torch.equal(layer.ff1.weight[:128],layer.ff1.weight[128:])
        assert layer.ff2.weight[:,128:].abs().sum()==0
    logits,value=new(*inputs);(logits*torch.arange(65)).mean().backward()
    assert all(layer.ff2.weight.grad[:,128:].abs().sum()>0 for layer in new.relations)


def test_new_hero_slot_expands_residual_heads():
    from sc2shop.gpu.hero_scope import prepare_hero_slots,validate_model_scope
    _,saved,_=source_and_inputs()
    expanded,_=expand(saved,hero_heads=True,hero_film_table=True)
    for key in ('hero.weight','hero_kind.weight','hero_local.weight','film_table.weight'):
        expanded['model'][key]=expanded['model'][key][:64]
    expanded['architecture']['hero_count']=63
    migrated,receipt=prepare_hero_slots(expanded)
    validate_model_scope(migrated['model'],{})
    assert receipt is not None
    for key in ('hero.weight','hero_kind.weight','hero_local.weight','film_table.weight'):
        assert migrated['model'][key].shape[0]==65
        assert migrated['model'][key][-1].abs().sum()==0
        torch.testing.assert_close(migrated['model'][key][:-1],expanded['model'][key])
