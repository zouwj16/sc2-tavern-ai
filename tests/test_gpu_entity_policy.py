import numpy as np
import torch


def test_entity_actor_torch_jax_and_gradients():
    check_policy(0,False,False)
    check_policy(1,True,True)
    check_policy(1,True,True,True)
    check_policy(1,True,True,False,True,True)
    check_policy(1,True,True,descriptor_width=128)
    check_policy(3,True,True,fasthead=True,hybrid=True)


def check_policy(layers,rich,legacy,related=False,core=False,fasthead=False,descriptor_width=32,hybrid=False):
    import jax
    import jax.numpy as jnp
    from sc2shop.gpu.structured_policy import EntityPolicy
    from sc2shop.gpu.jax_training import forward
    torch.manual_seed(19)
    torch.set_num_threads(2)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    feature_count=1300+7*(descriptor_width-32)
    model=EntityPolicy(feature_count,100,128,32,layers,rich,legacy,related,core,fasthead,descriptor_width,hybrid).to(device)
    if related:
        with torch.no_grad():
            model.relations[0].relation_bias.normal_(0,.1)
            model.relations[0].same_template_bias.normal_(0,.1)
    features=torch.rand(4,feature_count,device=device)*.3
    templates=torch.randint(0,150,(4,31),device=device)
    units=torch.randint(0,100,(4,28),device=device)
    mask=torch.rand(4,65,device=device)>.3
    with torch.no_grad(): reference=model(features,templates,units,mask)
    params={k:jnp.array(v.detach().cpu().numpy()) for k,v in model.state_dict().items()}
    obs=tuple(jnp.array(x.cpu().numpy()) for x in (features,templates,units,mask))
    actual=jax.jit(forward)(params,*obs)
    np.testing.assert_allclose(np.asarray(actual[0])[mask.cpu().numpy()],reference[0].cpu().numpy()[mask.cpu().numpy()],atol=.02,rtol=.03)
    np.testing.assert_allclose(np.asarray(actual[1]),reference[1].cpu().numpy(),atol=.02,rtol=.03)
    # Use legal logsumexp so random masks cannot turn the objective infinite.
    gradient=jax.jit(jax.grad(lambda p: jax.nn.logsumexp(forward(p,*obs)[0],-1).mean()))(params)
    assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(gradient))
    assert np.linalg.norm(np.asarray(gradient['entity.0.weight']))>0


def test_kind_zero_and_legal_options_are_present():
    import jax.numpy as jnp
    from sc2shop.gpu.structured_policy import EntityPolicy, choice_actions
    from sc2shop.gpu.jax_training import forward
    torch.manual_seed(31)
    model=EntityPolicy(1300,100,128,32,1,True,True)
    o=model.global_features+665
    features=torch.rand(1,1300)*.3;features[:,o:o+80]=0
    templates=torch.randint(1,150,(1,31));units=torch.randint(0,100,(1,28))
    mask=torch.zeros(1,65,dtype=torch.bool);mask[:,0]=True
    content=features.clone();content[:,o+1]=.3
    legal=mask.clone();legal[:,choice_actions()[0]]=True
    params={k:jnp.array(v.detach().numpy()) for k,v in model.state_dict().items()}
    for f,m in ((features,mask),(content,mask),(features,legal)):
        np.testing.assert_allclose(np.asarray(forward(params,*(jnp.array(x.numpy()) for x in (f,templates,units,m)))[1]),
                                   model(f,templates,units,m)[1].detach().numpy(),atol=.02,rtol=.03)
    with torch.no_grad():
        empty=model(features,templates,units,mask)[1]
        # The critic only sees the context token and pooled readout, so both changes must reach it.
        assert not torch.allclose(model(content,templates,units,mask)[1],empty)
        assert not torch.allclose(model(features,templates,units,legal)[1],empty)


def test_hero_film_starts_as_base_and_matches_jax():
    import jax
    import jax.numpy as jnp
    from sc2shop.gpu.structured_policy import EntityPolicy
    from sc2shop.gpu.jax_training import forward
    torch.manual_seed(37)
    features=torch.rand(4,1300)*.3;features[:,1]=torch.log1p(torch.tensor([3.,17.,30.,48.]))*.2
    templates=torch.randint(0,150,(4,31));units=torch.randint(0,100,(4,28));mask=torch.rand(4,65)>.3
    for hybrid in (False,True):
        base=EntityPolicy(1300,100,128,32,3,True,True,fasthead=hybrid,hybrid=hybrid)
        film=EntityPolicy(1300,100,128,32,3,True,True,fasthead=hybrid,hybrid=hybrid,hero_film=True)
        missing=film.load_state_dict(base.state_dict(),strict=False).missing_keys
        assert sorted(missing)==['film.bias','film.weight']
        with torch.no_grad():
            for x,y in zip(base(features,templates,units,mask),film(features,templates,units,mask)):
                torch.testing.assert_close(x,y)
            film.film.weight.normal_(0,.2);film.film.bias.normal_(0,.1)
            reference=film(features,templates,units,mask)
        assert not torch.allclose(reference[1],base(features,templates,units,mask)[1].detach())
        params={k:jnp.array(v.detach().numpy()) for k,v in film.state_dict().items()}
        obs=tuple(jnp.array(x.numpy()) for x in (features,templates,units,mask))
        actual=jax.jit(forward)(params,*obs);legal=mask.numpy()
        np.testing.assert_allclose(np.asarray(actual[0])[legal],reference[0].numpy()[legal],atol=.02,rtol=.03)
        np.testing.assert_allclose(np.asarray(actual[1]),reference[1].numpy(),atol=.02,rtol=.03)
        gradient=jax.jit(jax.grad(lambda p: jax.nn.logsumexp(forward(p,*obs)[0],-1).mean()))(params)
        assert np.linalg.norm(np.asarray(gradient['film.weight']))>0


def test_hero_heads_match_jax_and_receive_isolated_gradients():
    import jax
    import jax.numpy as jnp
    from sc2shop.gpu.structured_policy import EntityPolicy
    from sc2shop.gpu.jax_training import forward
    torch.manual_seed(37);torch.set_num_threads(2)
    model=EntityPolicy(1300,100,128,32,2,True,True)
    model.add_hero_heads()
    features=torch.rand(4,1300)*.3
    features[:,1]=torch.log1p(torch.tensor([3.,17.,30.,48.]))*.2
    templates=torch.randint(0,150,(4,31));units=torch.randint(0,100,(4,28));mask=torch.rand(4,65)>.3
    with torch.no_grad():
        model.hero_kind.weight.normal_(0,.1);model.hero_local.weight.normal_(0,.1)
        reference=model(features,templates,units,mask)
    params={k:jnp.array(v.detach().numpy()) for k,v in model.state_dict().items()}
    obs=tuple(jnp.array(x.numpy()) for x in (features,templates,units,mask))
    actual=jax.jit(forward)(params,*obs);legal=mask.numpy()
    np.testing.assert_allclose(np.asarray(actual[0])[legal],reference[0].numpy()[legal],atol=.03,rtol=.03)
    np.testing.assert_allclose(np.asarray(actual[1]),reference[1].numpy(),atol=.02,rtol=.03)
    gradient=jax.jit(jax.grad(lambda p:jnp.where(obs[3],forward(p,*obs)[0]*jnp.arange(65),0).mean()))(params)
    for key in ('hero_kind.weight','hero_local.weight'):
        assert np.linalg.norm(np.asarray(gradient[key])[[3,17,30,48]])>0
        np.testing.assert_array_equal(np.asarray(gradient[key])[2],0)


def test_hero_film_table_matches_jax():
    import jax
    import jax.numpy as jnp
    from sc2shop.gpu.structured_policy import make_policy
    from sc2shop.gpu.jax_training import forward
    torch.manual_seed(41);torch.set_num_threads(2)
    model=make_policy(1300,100,128,'entity-herofilmtable-rich-legacy-2',32,64)
    features=torch.rand(4,1300)*.3
    features[:,1]=torch.log1p(torch.tensor([3.,17.,30.,48.]))*.2
    templates=torch.randint(0,150,(4,31));units=torch.randint(0,100,(4,28));mask=torch.rand(4,65)>.3
    with torch.no_grad():
        model.film_table.weight.normal_(0,.1)
        reference=model(features,templates,units,mask)
    params={k:jnp.array(v.detach().numpy()) for k,v in model.state_dict().items()}
    obs=tuple(jnp.array(x.numpy()) for x in (features,templates,units,mask))
    actual=jax.jit(forward)(params,*obs);legal=mask.numpy()
    np.testing.assert_allclose(np.asarray(actual[0])[legal],reference[0].numpy()[legal],atol=.03,rtol=.03)
    np.testing.assert_allclose(np.asarray(actual[1]),reference[1].numpy(),atol=.02,rtol=.03)
    gradient=jax.jit(jax.grad(lambda p:jnp.where(obs[3],forward(p,*obs)[0]*jnp.arange(65),0).mean()))(params)
    assert np.linalg.norm(np.asarray(gradient['film_table.weight'])[[3,17,30,48]])>0
    np.testing.assert_array_equal(np.asarray(gradient['film_table.weight'])[2],0)


def test_detached_critic_preserves_outputs_and_policy_gradients():
    import jax
    import jax.numpy as jnp
    from sc2shop.gpu.structured_policy import EntityPolicy
    from sc2shop.gpu.training import Policy
    from sc2shop.gpu.jax_training import forward
    torch.manual_seed(27)
    obs=(jnp.full((3,1300),.1),jnp.ones((3,31),jnp.int32),
         jnp.ones((3,28),jnp.int32),jnp.ones((3,65),bool))
    for model in (Policy(1300,100,32,compact_units=True),EntityPolicy(1300,100,64,32,1,True,True)):
        params={k:jnp.asarray(v.detach().numpy()) for k,v in model.state_dict().items()}
        detached=lambda p:forward(p,*obs,detach_critic=True)
        ordinary=lambda p:forward(p,*obs)
        for x,y in zip(detached(params),ordinary(params)):
            np.testing.assert_array_equal(x,y)
        policy_grad=lambda fn:jax.jit(jax.grad(lambda p:jax.nn.log_softmax(fn(p)[0])[:,0].mean()))(params)
        for x,y in zip(jax.tree.leaves(policy_grad(detached)),jax.tree.leaves(policy_grad(ordinary))):
            np.testing.assert_array_equal(x,y)
        value_grad=lambda fn:jax.jit(jax.grad(lambda p:jnp.square(fn(p)[1]-1).mean()))(params)
        isolated=value_grad(detached);shared=value_grad(ordinary)
        assert sum(float(jnp.square(v).sum()) for k,v in shared.items() if not k.startswith('critic.'))>0
        for name,value in isolated.items():
            if name.startswith('critic.'):
                np.testing.assert_array_equal(value,shared[name])
            else:
                np.testing.assert_array_equal(value,jnp.zeros_like(value))
