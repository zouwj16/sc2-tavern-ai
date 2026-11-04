"""Optional small JAX math tests, separate from throughput measurements."""
import importlib.util
import unittest
import numpy as np


@unittest.skipUnless(importlib.util.find_spec('jax'), 'optional JAX backend not installed')
class JaxMathTest(unittest.TestCase):
    def test_zero_reference_skips_execution_and_can_reactivate_without_state_reset(self):
        import jax
        import jax.numpy as jnp
        import torch
        from unittest.mock import patch
        from sc2shop.gpu.jax_training import Learner
        model=torch.nn.ParameterDict({'logits':torch.nn.Parameter(torch.tensor([.2,-.1]))})
        data=(jnp.zeros((8,1)),jnp.zeros((8,1)),jnp.zeros((8,1)),jnp.ones((8,2),bool),
              jnp.zeros(8,jnp.int32),jnp.full(8,-jnp.log(2.)),jnp.ones(8),jnp.zeros(8))
        order=jnp.arange(8).reshape(2,4);calls=[]
        def policy(p,f,*unused):
            if 'reference_marker' in p:jax.debug.callback(lambda _:calls.append(True),p['reference_marker'])
            return jnp.broadcast_to(p['logits'],(len(f),2)),jnp.zeros(len(f))
        with patch('sc2shop.gpu.jax_training.forward',side_effect=policy):
            plain=Learner(model,lr=1e-4,microbatch=2)
            learner=Learner(model,lr=1e-4,microbatch=2,reference_enabled=True)
            learner.reference_params={'logits':jnp.array([-1.,1.]),'reference_marker':jnp.array(1)}
            learner.set_hyper(reference_kl_coef=0.)
            learner.learn(data,order);plain.learn(data,order);jax.block_until_ready(learner.step)
            self.assertEqual(calls,[])
            self.assertEqual(float(learner.last_statistics['reference_kl_loss']),0.)
            for key in ('params','m','v','step'):
                for actual,want in zip(jax.tree.leaves(getattr(learner,key)),jax.tree.leaves(getattr(plain,key))):
                    np.testing.assert_allclose(actual,want,rtol=1e-6,atol=1e-8)
            learner.set_hyper(reference_kl_coef=.3)
            learner.learn(data,order);jax.block_until_ready(learner.step);jax.effects_barrier()
            self.assertTrue(calls)
            self.assertGreater(float(learner.last_statistics['reference_kl_loss']),0.)
            self.assertEqual(int(learner.step),4)
            compiled=learner.update._cache_size();calls.clear()
            learner.set_hyper(reference_kl_coef=0.)
            learner.learn(data,order);jax.block_until_ready(learner.step);jax.effects_barrier()
            self.assertEqual(calls,[])
            self.assertEqual(learner.update._cache_size(),compiled)
            self.assertEqual(int(learner.step),6)

    def test_kl_stop_preserves_adam_and_skips_remaining_batches(self):
        import jax
        import jax.numpy as jnp
        import torch
        from unittest.mock import patch
        from sc2shop.gpu.jax_training import Learner
        model=torch.nn.ParameterDict({'logits':torch.nn.Parameter(torch.zeros(2))})
        data=(jnp.zeros((12,1)),jnp.zeros((12,1)),jnp.zeros((12,1)),jnp.ones((12,2),bool),
              jnp.zeros(12,jnp.int32),jnp.full(12,-jnp.log(2.)).at[4:8].add(-1.),jnp.ones(12),jnp.zeros(12))
        order=jnp.arange(12).reshape(3,4)
        with patch('sc2shop.gpu.jax_training.forward',side_effect=lambda p,f,*a:(jnp.broadcast_to(p['logits'],(len(f),2)),jnp.zeros(len(f)))):
            expected=Learner(model,lr=1e-4,microbatch=2)
            expected.learn(data,order[:1])
            learner=Learner(model,lr=1e-4,microbatch=2);learner.target_kl=jnp.array(.03)
            learner.learn(data,order)
            for key in ('params','m','v','step'):
                for actual,want in zip(jax.tree.leaves(getattr(learner,key)),jax.tree.leaves(getattr(expected,key))):
                    np.testing.assert_array_equal(actual,want)
            self.assertEqual(int(learner.last_statistics['optimizer_batches']),1)
            self.assertEqual(int(learner.last_statistics['attempted_batches']),2)
            self.assertTrue(bool(learner.last_statistics['kl_stopped']))
            self.assertGreater(float(learner.last_statistics['stop_kl']),.03)
            # A rejection on the first batch leaves all optimizer state intact.
            before=learner.checkpoint();learner.learn(data,order[1:])
            for key in ('params','m','v','step'):
                for actual,want in zip(jax.tree.leaves(getattr(learner,key)),jax.tree.leaves(before[key])):
                    np.testing.assert_array_equal(actual,want.numpy())
            self.assertEqual(int(learner.last_statistics['optimizer_batches']),0)
        # Distillation uses a separate loss with no PPO KL estimator.
        custom=Learner(model,loss_function=lambda p,*args:jnp.square(p['logits']-1).sum())
        custom.target_kl=jnp.array(.03);custom.learn(data,order)
        self.assertEqual(int(custom.step),3)

    def test_reference_subsampling_is_an_unbiased_loss_and_gradient(self):
        import jax
        import jax.numpy as jnp
        from unittest.mock import patch
        from sc2shop.gpu.jax_training import objective_with_statistics
        logits=jnp.arange(24,dtype=jnp.float32).reshape(8,3)/17
        target=jax.nn.log_softmax(jnp.sin(logits*5))
        data=(jnp.arange(8)[:,None],jnp.zeros((8,1)),jnp.zeros((8,1)),jnp.ones((8,3),bool),
              jnp.zeros(8,jnp.int32),jnp.zeros(8),jnp.zeros(8),jnp.zeros(8),target)
        with patch('sc2shop.gpu.jax_training.forward',side_effect=lambda p,f,*args:(p[f[:,0]],jnp.zeros(len(f)))):
            def loss(p,offset,stride):
                order=jnp.roll(jnp.arange(8),-offset)
                return objective_with_statistics(p,data,order,.2,0.,0.,reference_coef=.3,
                    reference_logp=target[order[::stride]],reference_stride=stride)[0]
            expected=loss(logits,0,1);gradient=jax.grad(loss)(logits,0,1)
            actual=jnp.mean(jnp.stack([loss(logits,i,4) for i in range(4)]))
            sampled_gradient=jnp.mean(jnp.stack([jax.grad(loss)(logits,i,4) for i in range(4)]),0)
            np.testing.assert_allclose(actual,expected,rtol=1e-6)
            np.testing.assert_allclose(sampled_gradient,gradient,rtol=1e-6,atol=1e-8)

    def test_reference_kl_matches_cpu_and_gradient(self):
        import jax
        import jax.numpy as jnp
        import torch
        from unittest.mock import patch
        from sc2shop.gpu.jax_training import objective_with_statistics
        from sc2shop.rl.algorithms.ppo_controls import exact_kl
        reference=jax.nn.log_softmax(jnp.array([[1.,-.5,-1e9],[.2,.8,-.4]]))
        logits=jnp.array([[.3,.1,-1e9],[-.2,.4,.9]])
        mask=reference>-1e8
        data=(jnp.zeros((2,1)),jnp.zeros((2,1)),jnp.zeros((2,1)),mask,jnp.zeros(2,jnp.int32),
              jnp.zeros(2),jnp.zeros(2),jnp.zeros(2),reference)
        x=torch.tensor(np.asarray(logits),requires_grad=True)
        expected=exact_kl(torch.tensor(np.asarray(reference)),x.log_softmax(-1)).mean();expected.backward()
        with patch('sc2shop.gpu.jax_training.forward',side_effect=lambda p,*args:(p,jnp.zeros(2))):
            f=lambda p:objective_with_statistics(p,data,jnp.arange(2),.2,0.,0.,reference_coef=.3)
            loss,stats=f(logits)
            self.assertAlmostEqual(float(loss),.3*expected.item(),places=6)
            self.assertAlmostEqual(float(stats[-1]),expected.item(),places=6)
            np.testing.assert_allclose(jax.grad(lambda p:f(p)[0])(logits),x.grad.numpy()*.3,atol=1e-7)

    def test_distillation_kl_removes_only_teacher_entropy(self):
        import jax
        import jax.numpy as jnp
        from unittest.mock import patch
        from sc2shop.gpu.distillation import objective
        teacher=jnp.array([[1.,-.5,-1e9],[.2,.8,-.4]])
        logits=jnp.array([[.3,.1,-1e9],[-.2,.4,.9]])
        mask=teacher>-1e8
        data=(jnp.zeros((2,1)),jnp.zeros((2,1)),jnp.zeros((2,1)),mask,teacher,jnp.zeros(2))
        index=jnp.arange(2)
        def old(p):
            soft=-(jax.nn.softmax(teacher)*jax.nn.log_softmax(p)).sum(-1).mean()
            hard=-jnp.take_along_axis(jax.nn.log_softmax(p),teacher.argmax(-1)[:,None],1).mean()
            return .75*soft+.25*hard
        with patch('sc2shop.gpu.distillation.forward',side_effect=lambda p,*args:(p,jnp.zeros(2))):
            new=lambda p:objective(p,data,index,1.,.25,0.)
            entropy=-(jax.nn.softmax(teacher)*jax.nn.log_softmax(teacher)).sum(-1).mean()
            np.testing.assert_allclose(old(logits)-new(logits),.75*entropy,rtol=1e-6)
            np.testing.assert_allclose(jax.grad(old)(logits),jax.grad(new)(logits),atol=1e-7)
            self.assertAlmostEqual(float(objective(teacher,data,index,1.,0.,0.)),0.,places=7)

    def test_dropped_padding_preserves_embedding_and_gradients(self):
        import jax
        import jax.numpy as jnp
        from sc2shop.gpu.jax_training import embedding,bucketed_embedding
        rng=np.random.default_rng(82)
        table=jnp.asarray(rng.normal(size=(18,8)).astype(np.float32))
        ids=np.zeros((5,200),np.int32)
        for i,n in enumerate((0,1,7,200,200)):ids[i,:n]=rng.integers(1,18,size=n)
        ids[4]=3;ids=jnp.asarray(ids)
        gradient=jnp.asarray(rng.normal(size=(5,200,8)).astype(np.float32))
        reference=lambda p:jnp.where(ids[...,None]!=0,p[ids],0)
        np.testing.assert_array_equal(embedding(table,ids),reference(table))
        actual=jax.grad(lambda p:(embedding(p,ids)*gradient).sum())(table)
        expected=jax.grad(lambda p:(reference(p)*gradient).sum())(table)
        np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=1e-5)
        np.testing.assert_array_equal(np.asarray(actual[0]),np.zeros(8))
        bucketed=jax.grad(lambda p:(bucketed_embedding(p,ids,16)*gradient).sum())(table)
        np.testing.assert_allclose(bucketed,expected,rtol=1e-5,atol=1e-5)
        np.testing.assert_array_equal(np.asarray(bucketed[0]),np.zeros(8))

    def test_ppo_minibatch_statistics_are_pre_step_cpu_estimators(self):
        import jax
        import jax.numpy as jnp
        import torch
        from sc2shop.gpu.training import Policy
        from sc2shop.gpu import jax_training
        from sc2shop.gpu.jax_training import Learner,forward,objective
        torch.manual_seed(4);rng=np.random.default_rng(9)
        n,features=64,6+224
        model=Policy(features,20,width=16,compact_units=True)
        mask=rng.random((n,65))<.5;mask[:,0]=True
        actions=np.array([rng.choice(np.flatnonzero(row)) for row in mask])
        data=(jnp.asarray(rng.normal(size=(n,features)).astype(np.float16)),jnp.asarray(rng.integers(0,301,(n,31)).astype(np.int32)),
              jnp.asarray(rng.integers(0,20,(n,28)).astype(np.int16)),jnp.asarray(mask),jnp.asarray(actions),
              jnp.asarray(rng.normal(-1.,.3,n).astype(np.float32)),jnp.asarray(rng.normal(size=n).astype(np.float32)),
              jnp.asarray(rng.normal(size=n).astype(np.float32)))
        order=jnp.asarray(np.stack([rng.permutation(n) for _ in range(2)]).reshape(-1,16))
        def manual(params,index):
            # Reference PPO definitions, written out independently of the JAX learner.
            logits,value=forward(params,*(x[index] for x in data[:4]))
            lp=jax.nn.log_softmax(logits);adv=data[6][index]
            delta=jnp.take_along_axis(lp,data[4][index,None],1)[:,0]-data[5][index];ratio=jnp.exp(delta)
            return jnp.stack((-jnp.minimum(ratio*adv,jnp.clip(ratio,.8,1.2)*adv).mean(),.5*jnp.square(value-data[7][index]).mean(),
                              -(jnp.exp(lp)*lp).sum(-1).mean(),(ratio-1-delta).mean(),(jnp.abs(ratio-1)>.2).mean()))
        learner=Learner(model,lr=1e-3)
        learner.restore({'params':model.state_dict()})
        self.assertIs(type(learner.params),dict)
        # Reference: the previous compiled update body (scalar objective, no
        # statistics), recording the CPU definitions before each step.
        def previous(params,m,v,step):
            def body(c,index):
                params,m,v,step=c
                row=manual(params,index)
                g=jax.grad(objective)(params,data,index,.2,.02,.5)
                norm=jnp.sqrt(sum(jnp.square(x).sum() for x in jax.tree.leaves(g)));g=jax.tree.map(lambda x:x*jnp.minimum(1.,.5/(norm+1e-6)),g)
                m=jax.tree.map(lambda a,x:.9*a+.1*x,m,g);v=jax.tree.map(lambda a,x:.999*a+.001*x*x,v,g);step=step+1
                # torch clip_grad_norm_ returns the pre-clip norm.
                return (jax.tree.map(lambda p,a,b:p-(1e-3/(1-.9**step))*a/(jnp.sqrt(b/(1-.999**step))+1e-5),params,m,v),m,v,step),jnp.append(row,norm)
            return jax.lax.scan(body,(params,m,v,step),order)
        (reference,_,_,_),expected=jax.jit(previous)(learner.params,learner.m,learner.v,learner.step)
        expected=np.asarray(expected)
        (actual,_,_,_),(_,statistics,_,_)=learner.update(learner.params,learner.m,learner.v,learner.step,data,order,learner.hyper)
        np.testing.assert_allclose(np.asarray(statistics),expected,rtol=1e-5,atol=1e-7)
        for name in reference:np.testing.assert_allclose(np.asarray(actual[name]),np.asarray(reference[name]),rtol=0,atol=1e-6)
        from sc2shop.gpu.jax_training import objective_with_statistics
        scalar=jax.jit(lambda p:jax.grad(objective)(p,data,order[0],.2,.02,.5))(learner.params)
        auxiliary=jax.jit(lambda p:jax.grad(objective_with_statistics,has_aux=True)(p,data,order[0],.2,.02,.5)[0])(learner.params)
        # Two separately compiled programs: XLA may fuse them differently, so equal up to float rounding.
        for name in scalar:np.testing.assert_allclose(np.asarray(scalar[name]),np.asarray(auxiliary[name]),rtol=1e-6,atol=1e-10)
        learner.learn(data,order)
        np.testing.assert_allclose([float(learner.last_statistics[k]) for k in learner.statistic_names],np.mean(expected,0),rtol=1e-4,atol=1e-6)
        self.assertIs(jax_training.objective,objective)
        hierarchical=Learner(model,lr=1e-3,hierarchical_entropy=True)
        hierarchical.learn(data,order)
        self.assertGreater(float(jnp.max(jnp.abs(hierarchical.params['actor.weight']-learner.params['actor.weight']))),1e-7)
        # Warmup runs on a fresh optimizer, as in rl_run.
        learner.reset_optimizer();before=learner.params
        learner.learn(data,order,value_only=True)
        warmup={k:float(x) for k,x in learner.last_statistics.items()}
        self.assertEqual((warmup['kl'],warmup['clip_fraction']),(0.,0.))
        self.assertTrue(all(np.isfinite([warmup[k] for k in learner.statistic_names])))
        np.testing.assert_array_equal(np.asarray(learner.params['actor.weight']),np.asarray(before['actor.weight']))
        guided=Learner(model,lr=1e-3,reference_enabled=True)
        guided.reference_params=guided.params
        frozen=guided.reference_params
        guided.set_hyper(reference_kl_coef=.3)
        self.assertAlmostEqual(float(guided.hyper[5]),.3,places=6)
        guided.learn(data,order)
        self.assertTrue(np.isfinite(float(guided.last_statistics['reference_kl_loss'])))
        for name in frozen:np.testing.assert_array_equal(guided.reference_params[name],frozen[name])
        restored=Learner(model,reference_enabled=True);restored.restore(guided.checkpoint())
        for name in frozen:np.testing.assert_array_equal(restored.reference_params[name],frozen[name])

    def test_cuda_statistics_action_mapping(self):
        from sc2shop.gpu.rl_run import rollout_metrics
        from sc2shop.gpu.structured_policy import action_kinds
        from sc2shop.gpu.diagnostics import action_id
        from sc2shop.native.state import actions
        import torch
        from types import SimpleNamespace
        kinds=action_kinds()
        self.assertEqual(len(kinds),65)
        for action in actions():
            if action.kind=='choose' and action.index>10:continue
            if action.kind=='choice_button' and action.index:continue
            self.assertEqual(kinds[action_id(action)],action.kind)
        self.assertEqual(kinds[53:63],['choose']*10)
        self.assertEqual(kinds[63:],['choice_button','hero_skill'])
        trainer=SimpleNamespace(values=torch.zeros(1,65),actions=torch.arange(65).reshape(1,65),
            rewards=torch.zeros(1,65),obs=(None,None,None,torch.ones(1,65,65,dtype=torch.bool)))
        result=rollout_metrics(trainer,torch.ones(1,65),torch.ones(1,65),kinds)
        self.assertAlmostEqual(sum(result['action_fraction'].values()),1.)
        self.assertAlmostEqual(result['action_fraction']['hero_skill'],1/65)

    def test_rollout_metrics_match_cpu_diagnostics(self):
        import torch
        from types import SimpleNamespace
        from sc2shop.gpu.rl_run import rollout_metrics
        from sc2shop.native.state import actions
        from sc2shop.rl.monitoring import diagnostics
        rng=np.random.default_rng(3);horizon,batch=5,7
        schema=[dict(kind=a.kind) for a in actions()];kinds=[a['kind'] for a in schema]
        mask=rng.random((horizon,batch,len(kinds)))<.4;mask[...,0]=True
        chosen=np.array([[rng.choice(np.flatnonzero(m)) for m in row] for row in mask])
        values,returns,advantage,rewards=(rng.normal(size=(horizon,batch)).astype(np.float32) for _ in range(4))
        trainer=SimpleNamespace(values=torch.as_tensor(values),actions=torch.as_tensor(chosen),rewards=torch.as_tensor(rewards),
                                obs=(None,None,None,torch.as_tensor(mask)))
        actual=rollout_metrics(trainer,torch.as_tensor(advantage),torch.as_tensor(returns),kinds)
        expected=diagnostics(values,returns,advantage,chosen,[dict(mask=m) for m in mask.reshape(-1,len(kinds))],schema)
        expected['mean_reward']=float(np.mean(rewards))
        self.assertEqual(set(actual),set(expected))
        self.assertEqual(actual['action_fraction'].keys(),expected['action_fraction'].keys())
        for key,value in expected.items():
            if key=='action_fraction':
                for kind in value:self.assertAlmostEqual(actual[key][kind],value[kind],places=12)
            else:self.assertAlmostEqual(actual[key],value,places=5,msg=key)


if __name__=='__main__':unittest.main()
