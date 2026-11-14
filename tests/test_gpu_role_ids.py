"""Exact ordered fusion identities, trainable projection and full-state migration."""
import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from sc2shop.gpu.role_ids import ARTANIS_GUARD_ROLE_ID, ENCODING, PARAMETER, migrate
from sc2shop.gpu.structured_policy import make_policy
from sc2shop.gpu.tables import compile_tables

NETWORK = 'entity-rich-countdense-menuvocab-legacy-3'


def fixture():
    torch.manual_seed(42)
    features = torch.zeros(2, 160+665+80+224)
    features[:,160:825].reshape(2,7,95)[:,:,0] = .1386
    templates = torch.ones(2,59,dtype=torch.int32)
    templates[:,31:] = torch.tensor([59,60,64,65]*7)
    p = len(compile_tables().arrays['policy_unit_ids'])
    units = torch.zeros(2,7*p+20,dtype=torch.uint8)
    units[:,1:9] = 3
    return features, templates, units, torch.ones(2,65,dtype=torch.bool)


def model(roles=False):
    return make_policy(fixture()[0].shape[1],3609,256,
        NETWORK.replace('entity-', 'entity-roleids-', 1) if roles else NETWORK,32)


class OrderedRoleIdsTest(unittest.TestCase):
    def test_guard_observation_id_does_not_change_the_world_schema(self):
        source = Path('sc2shop/gpu/session.cuh').read_text()
        self.assertIn(f'constexpr int ARTANIS_GUARD_ROLE_ID={ARTANIS_GUARD_ROLE_ID};', source)
        self.assertNotIn('ARTANIS_GUARD_ROLE_ID', compile_tables().header)

    def test_zero_projection_preserves_policy_and_both_orders(self):
        old=model();new=model(True)
        new.load_state_dict(dict(old.state_dict(), **{PARAMETER:new.role_projection.weight}))
        data=fixture()
        for actual,wanted in zip(new(*data),old(*data)):
            torch.testing.assert_close(actual,wanted,rtol=0,atol=0)
        seen=[]
        hook=new.role_projection.register_forward_pre_hook(lambda module,args:seen.append(args[0]))
        new(*data);hook.remove()
        expected=new.template(data[1][:,31:].long()).reshape(2,7,128)
        torch.testing.assert_close(seen[0],expected,rtol=0,atol=0)
        # Every position gets a gradient even on the first, zero-projection step.
        new(*data)[1].sum().backward()
        gradient=new.role_projection.weight.grad.reshape(32,4,32).abs().sum((0,2))
        self.assertTrue(torch.all(gradient>0))

    def test_colliding_scalar_ids_and_order_are_distinct(self):
        data=fixture();policy=model(True)
        with torch.no_grad():policy.role_projection.weight.normal_(0,.03)
        base=policy(*data)[0]
        for index in range(4):
            changed=data[1].clone();changed[:,31+index]+=1
            self.assertFalse(torch.equal(base,policy(data[0],changed,data[2],data[3])[0]))
        swapped=data[1].clone();swapped[:,31:33]=swapped[:,31:33].flip(-1)
        self.assertFalse(torch.equal(base,policy(data[0],swapped,data[2],data[3])[0]))
        # ID 0 is absent, regardless of a checkpoint's padding embedding value.
        empty=data[1].clone();empty[:,31:]=0
        before=policy(data[0],empty,data[2],data[3])
        with torch.no_grad():policy.template.weight[0].fill_(100)
        for a,b in zip(before,policy(data[0],empty,data[2],data[3])):
            torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_migration_preserves_existing_weights_adam_worlds_and_rng(self):
        old=model();weights=old.state_dict()
        optimizer=torch.optim.Adam(old.parameters())
        checkpoint=dict(model=weights, optimizer=optimizer.state_dict(),
            jax_learner=dict(params=weights, m={k:torch.full_like(v,.1) for k,v in weights.items()},
                v={k:torch.full_like(v,.2) for k,v in weights.items()},reference_params=weights,step=torch.tensor(1200)),
            architecture=dict(kind='gpu-'+NETWORK,observation_encoding='rich-countdense-menu',width=256,token_width=32),
            worlds=torch.arange(20,dtype=torch.uint8),torch_rng=torch.get_rng_state(),cuda_rng=torch.arange(8),
            applied_profile=dict(gpu_observation_encoding='rich-countdense-menu'),
            gpu_live_control=dict(base=dict(gpu_observation_encoding='rich-countdense-menu')),
            updates=25,steps=2048,training_seconds=12.)
        before=copy.deepcopy(checkpoint);result=migrate(checkpoint)
        self.assertNotIn(PARAMETER,checkpoint['model'])
        for name in ('params','m','v','reference_params'):
            for key,value in before['jax_learner'][name].items():
                self.assertTrue(torch.equal(result['jax_learner'][name][key],value))
            self.assertEqual(int(torch.count_nonzero(result['jax_learner'][name][PARAMETER])),0)
        for key in ('worlds','torch_rng','cuda_rng'):
            self.assertTrue(torch.equal(result[key],before[key]))
        for key in ('updates','steps','training_seconds'):
            self.assertEqual(result[key],before[key])
        self.assertEqual(result['architecture']['observation_encoding'],ENCODING)
        self.assertEqual(result['jax_learner']['step'],before['jax_learner']['step'])
        new=model(True);new.load_state_dict(result['model'],strict=True)
        torch.optim.Adam(new.parameters()).load_state_dict(result['optimizer'])
        with self.assertRaises(ValueError):migrate(result)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required for JAX policy validation')
    def test_jax_cuda_order_sensitivity_and_gradient(self):
        import jax
        from sc2shop.gpu.jax_training import forward
        data=tuple(t.cuda() for t in fixture());policy=model(True).cuda()
        with torch.no_grad():policy.role_projection.weight.normal_(0,.01)
        params={k:jax.dlpack.from_dlpack(v.detach()) for k,v in policy.state_dict().items()}
        inputs=tuple(jax.dlpack.from_dlpack(t) for t in data)
        actual=jax.jit(forward)(params,*inputs)
        expected=policy(*data)
        for a,b in zip(actual,expected):
            np.testing.assert_allclose(np.asarray(a),b.detach().cpu().numpy(),atol=.02,rtol=.02)
        swapped=inputs[1].at[:,31:33].set(inputs[1][:,31:33][:,::-1])
        other=jax.jit(forward)(params,inputs[0],swapped,inputs[2],inputs[3])
        self.assertFalse(np.array_equal(np.asarray(actual[0]),np.asarray(other[0])))
        grad=jax.jit(jax.grad(lambda p:forward(p,*inputs)[1].sum()))(params)
        self.assertTrue(np.all(np.abs(np.asarray(grad[PARAMETER])).reshape(32,4,32).sum((0,2))>0))
        for card_id in (59,60,64,65):
            self.assertGreater(float(np.abs(np.asarray(grad['template.weight'])[card_id]).sum()),0.)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required for observation kernel validation')
    def test_cuda_exact_ids_all_slots_padding_and_unchanged_worlds(self):
        from sc2shop.gpu.runtime import DeviceStorage
        from sc2shop.gpu.diagnostics import Inspector
        with tempfile.TemporaryDirectory() as directory:
            env=DeviceStorage(160,Path(directory),unit_encoding=ENCODING)
            env.reset(torch.arange(160,device='cuda'),torch.ones(160,device='cuda',dtype=torch.int32),
                torch.full((160,),8190,device='cuda',dtype=torch.int32))
            inspector=Inspector(env,Path(directory));W=inspector.layout['World'];C=inspector.layout['Card']
            worlds=env.state.cpu().numpy().copy();expected=np.zeros((160,7,4),np.int32)
            for row in range(160):
                for slot in range(7):
                    offset=W['board']+(slot+1)*C['size']
                    def put(field,values):
                        values=np.asarray(values,dtype=np.int32).reshape(-1)
                        worlds[row,offset+C[field]:offset+C[field]+values.nbytes]=values.view(np.uint8)
                    present=slot!=6;count=slot%5
                    put('present',int(present));put('template_id',1);put('tier',1)
                    put('role_count',count);put('unit_count',0);put('upgrade_count',0)
                    guard=row%2==1
                    put('artanis_guard',int(guard))
                    roles=np.zeros((4,6),np.int32)
                    roles[:,0]=[(row+i)%153+1 for i in range(4)]
                    roles[:,1]=4;roles[:,2:]=np.arange(16).reshape(4,4)
                    put('roles',roles)
                    if present:
                        expected[row,slot,:count]=roles[:count,0]
                        if guard and count<4:
                            expected[row,slot,count]=ARTANIS_GUARD_ROLE_ID
            env.state.copy_(torch.from_numpy(worlds).cuda())
            obs=env.observe()
            np.testing.assert_array_equal(obs[1][:,31:].cpu().numpy().reshape(160,7,4),expected)
            self.assertEqual(obs[1].dtype,torch.int32)
            old=DeviceStorage(160,Path(directory),unit_encoding='rich-countdense-menu')
            old.state.copy_(env.state);legacy=old.observe()
            for a,b in zip((obs[0],obs[1][:,:31],obs[2],obs[3]),legacy):
                self.assertTrue(torch.equal(a,b))
            np.testing.assert_array_equal(env.state.cpu().numpy(),worlds)


if __name__=='__main__':unittest.main()
