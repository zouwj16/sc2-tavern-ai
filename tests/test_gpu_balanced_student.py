"""CUDA integration: weighted labels, reward-only shaping and anchored student PPO."""
import numpy as np
import unittest
from unittest.mock import patch
import torch

if not torch.cuda.is_available():raise unittest.SkipTest('CUDA integration')


@patch('sc2shop.gpu.jax_training.forward')
def test_dense_and_sparse_router_use_scaled_values_and_same_actions(patched_forward):
    import jax
    import jax.numpy as jnp
    from sc2shop.gpu.merged_distillation import Router
    from sc2shop.gpu.distillation_router import SparseRouter
    from types import SimpleNamespace
    def forward(params,features,templates,units,mask):
        logits=jnp.broadcast_to(params['logits'],mask.shape)
        return logits,jnp.full((len(features),),params['value'])
    patched_forward.side_effect=forward
    ref=Router.__new__(Router);ref.torch=torch;ref.jax=jax
    ref.value_scales=torch.tensor([1.,.7,.5,.4,.25],device='cuda');ref.scales=ref.value_scales[:4]
    ref.specialists={2:4};ref.models=[]
    for i,value in enumerate((4.,6.,8.,7.,12.)):
        params={'logits':jax.nn.one_hot(i,65)*5,'value':jnp.array(value)}
        ref.models.append((SimpleNamespace(params=params,predict=forward),{'observation_encoding':'rich-countdense-menu-roles'}))
    features=torch.zeros((4,16),device='cuda');features[:,0]=np.log1p(1)/5
    features[:,1]=torch.tensor([np.log1p(h)/5 for h in (1,2,1,2)],device='cuda')
    obs=(features,torch.zeros((4,31),device='cuda',dtype=torch.int32),torch.zeros((4,28),device='cuda',dtype=torch.int16),torch.ones((4,65),device='cuda',dtype=torch.bool))
    ref.reset(4);sparse=SparseRouter(ref,chunk=2)
    for z_scale,expected in ((.5,[4.2,3.,4.2,3.]),(.9,[7.2,3.,7.2,3.])):
        ref.scales[2]=z_scale
        ref.reset(4);sparse.reset(4)
        dense=ref(obs);actual=sparse(obs)
        np.testing.assert_allclose(actual[1].cpu(),expected,rtol=1e-6)
        torch.testing.assert_close(actual[0],dense[0]);torch.testing.assert_close(actual[1],dense[1])


def test_card_balance_changes_reward_not_observations_or_gameplay(tmp_path):
    from sc2shop.gpu.runtime import DeviceStorage
    from sc2shop.gpu.diagnostics import Inspector
    from sc2shop.gpu.evaluation import FullEvaluator,device_options
    from sc2shop.native.rules import load_rules,default_packs
    from sc2shop.native.live_rules import empty_plan,normalize,effective
    rules=load_rules();plan=empty_plan();live,_=effective(normalize(plan,rules),0,rules)
    profile=dict(live_rules_effective=live,round_score_weights=[1/15]*15,scale=10000.,turn_action_limit=12,
                 freeze_end_turn=True,gpu_observation_encoding='descriptors')
    base=DeviceStorage(16,tmp_path,**device_options(profile))
    inspector=Inspector(base,tmp_path)
    factors={'terran':1.1,'zerg':.6,'protoss':.8,'neutral':.7}
    plan['permanent']['card_race_multipliers']=factors
    weighted_live,_=effective(normalize(plan,rules),0,rules)
    weighted_profile=dict(profile,live_rules_effective=weighted_live)
    weighted=DeviceStorage(16,tmp_path,**device_options(weighted_profile))
    seeds=np.arange(16)+2026110303
    cases=(seeds,np.arange(16)%8+1,np.array([sum(1<<p for p in default_packs(int(s))) for s in seeds]))
    records=[];observations=[];states=[];returns=[]
    for device,p in ((base,profile),(weighted,weighted_profile)):
        evaluator=FullEvaluator(device,tmp_path,p);total=torch.zeros(16,device='cuda');ticks=0;saved=[]
        generator=torch.Generator(device='cuda');generator.manual_seed(29)
        def predict(obs):
            nonlocal ticks
            if ticks:total.add_(device.rewards)
            else:total.copy_(device.state.view(torch.float32)[:,inspector.layout['World']['potential']//4])
            if ticks%16==0:saved.append(tuple(x.cpu().clone() for x in obs))
            ticks+=1
            logits=torch.rand(obs[3].shape,device='cuda',generator=generator)
            logits[:,4:20]+=2 # Buy available cards, then use other legal actions.
            return logits.masked_fill(~obs[3],-1e9),torch.zeros(16,device='cuda')
        rows,_=evaluator.run_device(cases,predict);total.add_(device.rewards)
        records.append(evaluator.reports.cpu().numpy().copy());returns.append(total.cpu().numpy())
        observations.append(saved);states.append(device.state.cpu().numpy().copy())
        assert len(rows)==16
    for a,b in zip(observations[0],observations[1]):
        for x,y in zip(a,b):torch.testing.assert_close(x,y,rtol=0,atol=0)
    # World.potential is the sole reward cache; completed worlds have potential zero.
    np.testing.assert_array_equal(states[0],states[1])
    np.testing.assert_array_equal(records[0],records[1])
    rounds=records[1];powers=rounds[:,:,8:16].copy()
    for world in range(16):
        for turn in range(16):
            for slot in range(7):
                if not rounds[world,turn,48+slot]:continue
                template=int(rounds[world,turn,16+slot]);race=rules.templates[template].race if template>0 else int(rounds[world,turn,40+slot])
                powers[world,turn,slot]*=[1.1,.6,.8,.7][race]
    expected=(powers.sum(2)*weighted.weights.cpu().numpy()).sum(1)/10000
    np.testing.assert_allclose(returns[1],expected,rtol=3e-5,atol=2e-6)
    assert np.max(np.abs(returns[1]-returns[0]))>.001
    # Removing the rule restores the factor table and rebases, with no world reset.
    weighted.apply_rules(profile,weighted_profile)
    torch.testing.assert_close(weighted.tables['card_reward_factors'],base.tables['card_reward_factors'])
    np.testing.assert_array_equal(weighted.state.cpu(),states[1])


def test_ppo_builds_student_dimensions_and_preserves_reference_on_restore(tmp_path):
    import jax
    from sc2shop.gpu.runtime import DeviceStorage
    from sc2shop.gpu.rl_run import build_trainer
    from sc2shop.gpu.distillation import student
    env=DeviceStorage(8,tmp_path,unit_encoding='rich-countdense-menu-roles-rewards-heroes63',turn_limit=12)
    architecture=dict(kind='gpu-entity-heromem-rewardids-roleids-rich-countdense-menuvocab-legacy-2',width=256,
                      token_width=128,ffn_width=128,local_head_width=128,hero_count=64)
    profile=dict(lr=3e-5,entropy=.01,clip=.2,gae_lambda=.95,reference_kl_coef=.3)
    trainer=build_trainer(dict(architecture=architecture,width=256,rollout=2,minibatch=16,epochs=1),profile,env)
    initial=student(env,architecture).state_dict()
    trainer.model.load_state_dict(initial);trainer.learner.restore({'params':initial})
    trainer.learner.reference_params=trainer.learner.params
    trainer.learner.set_hyper(reference_kl_coef=.3)
    seeds=torch.arange(8,device='cuda',dtype=torch.int64)
    env.reset(seeds,torch.ones(8,device='cuda',dtype=torch.int32),torch.full((8,),30,device='cuda',dtype=torch.int32))
    advantage,returns=trainer.collect();trainer.learn(advantage,returns)
    for k,v in initial.items():
        np.testing.assert_array_equal(np.asarray(trainer.learner.reference_params[k]),v.cpu())
    saved=trainer.learner.checkpoint()
    trainer.learner.restore(saved)
    for k,v in saved['reference_params'].items():
        np.testing.assert_array_equal(np.asarray(trainer.learner.reference_params[k]),v.cpu().numpy())
