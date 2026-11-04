"""Offline checks for the full-vocabulary, order-independent card encoder."""
import unittest
import numpy as np
import torch
from sc2shop.gpu.structured_policy import make_policy


class UnitCountsTest(unittest.TestCase):
    def inputs(self):
        torch.manual_seed(42)
        features=torch.zeros(2,160+665+80)
        features[:,160:160+665].reshape(2,7,95)[:,:,0]=.1386
        units=torch.zeros(2,7,200,dtype=torch.int32)
        ids=torch.arange(1,201,dtype=torch.int32)
        units[:,0]=ids|(1<<16)
        units[:,1,0]=3599|(200<<16)
        templates=torch.ones(2,31,dtype=torch.int32)
        mask=torch.ones(2,65,dtype=torch.bool)
        return features,templates,units.flatten(1),mask

    def test_all_200_types_and_tail_vocabulary_receive_gradient(self):
        data=self.inputs();model=make_policy(data[0].shape[1],3609,256,'entity-rich-counts-legacy-3',128)
        seen=[]
        hook=model.entity.register_forward_pre_hook(lambda m,args:seen.append(args[0]))
        model(*data);hook.remove()
        seen[0][... ,95:159].sum().backward()
        self.assertTrue(torch.all(model.count_unit.weight.grad[1:201].abs().sum(1)>0))
        self.assertGreater(float(model.count_unit.weight.grad[3599].abs().sum()),0)

    def test_permuted_histogram_and_count_sensitivity(self):
        data=self.inputs();model=make_policy(data[0].shape[1],3609,256,'entity-rich-counts-legacy-3',32).eval()
        before=model(*data)
        permuted=data[2].reshape(2,7,200).flip(-1).flatten(1)
        after=model(data[0],data[1],permuted,data[3])
        for a,b in zip(before,after):torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-5)
        changed=data[2].clone();changed[:,200]=3599|(100<<16)
        self.assertFalse(torch.equal(model(data[0],data[1],changed,data[3])[0],before[0]))

    def test_jax_matches_torch(self):
        import jax
        from sc2shop.gpu.jax_training import forward
        data=self.inputs();model=make_policy(data[0].shape[1],3609,256,'entity-rich-counts-legacy-3',32).eval()
        params={k:jax.numpy.asarray(v.detach().numpy()) for k,v in model.state_dict().items()}
        result=jax.jit(forward)(params,*(jax.numpy.asarray(t.numpy()) for t in data))
        expected=model(*data)
        for actual,wanted in zip(result,expected):np.testing.assert_allclose(np.asarray(actual),wanted.detach().numpy(),atol=.015,rtol=.02)

    def test_compact_dense_counts_keep_all_types_and_match_jax(self):
        import jax
        from sc2shop.gpu.tables import compile_tables
        from sc2shop.gpu.jax_training import forward
        ids=compile_tables().arrays['policy_unit_ids']
        features,templates,_,mask=self.inputs()
        features=torch.cat((features,torch.zeros(2,224)),1)
        model=make_policy(features.shape[1],3609,256,'entity-rich-countdense-legacy-3',32).eval()
        counts=torch.zeros(2,7,len(ids),dtype=torch.uint8)
        counts[:,0,1:201]=1;counts[:,1,-1]=200
        seen=[];hook=model.entity.register_forward_pre_hook(lambda m,args:seen.append(args[0]))
        data=(features,templates,counts.flatten(1),mask);expected=model(*data);hook.remove()
        seen[0][...,127:191].sum().backward()
        self.assertTrue(torch.all(model.count_unit.weight.grad[1:201].abs().sum(1)>0))
        self.assertGreater(float(model.count_unit.weight.grad[-1].abs().sum()),0)
        params={k:jax.numpy.asarray(v.detach().numpy()) for k,v in model.state_dict().items()}
        actual=jax.jit(forward)(params,*(jax.numpy.asarray(t.numpy()) for t in data))
        for a,b in zip(actual,expected):np.testing.assert_allclose(np.asarray(a),b.detach().numpy(),atol=.02,rtol=.02)


    def dense_inputs(self,menu):
        from sc2shop.gpu.tables import compile_tables
        p=len(compile_tables().arrays['policy_unit_ids'])
        features,templates,_,mask=self.inputs()
        features=torch.cat((features,torch.zeros(2,224)),1)
        counts=torch.zeros(2,7*p+(20 if menu else 0),dtype=torch.uint8)
        counts[:,1:9]=3;counts[:,p+5]=200
        if menu:counts[:,7*p:7*p+4]=torch.tensor([1,p-1,7,0],dtype=torch.uint8)
        return p,(features,templates,counts,mask)

    def test_out_of_vocabulary_column_never_reaches_the_policy(self):
        p,data=self.dense_inputs(False)
        model=make_policy(data[0].shape[1],3609,256,'entity-rich-countdense-legacy-3',32).eval()
        with torch.no_grad():model.count_unit.weight[0].normal_()
        polluted=data[2].clone();polluted[:,0]=17;polluted[:,p]=5
        for a,b in zip(model(*data),model(data[0],data[1],polluted,data[3])):torch.testing.assert_close(a,b)
        model(data[0],data[1],polluted,data[3])[0].sum().backward()
        self.assertEqual(float(model.count_unit.weight.grad[0].abs().sum()),0.)

    def test_exact_menu_units_use_the_policy_vocabulary(self):
        import jax
        from sc2shop.gpu.jax_training import forward
        p,data=self.dense_inputs(True)
        model=make_policy(data[0].shape[1],3609,256,'entity-rich-countdense-menuvocab-legacy-3',32).eval()
        self.assertEqual(model.unit.num_embeddings,p)
        with torch.no_grad():model.unit.weight[1:].normal_();model.option_unit.weight.normal_()
        before=model(*data)
        changed=data[2].clone();changed[:,7*p+1]=p-2
        self.assertFalse(torch.equal(model(data[0],data[1],changed,data[3])[0],before[0]))
        unknown=data[2].clone();unknown[:,7*p+3]=p;empty=data[2].clone();empty[:,7*p+3]=0
        torch.testing.assert_close(model(data[0],data[1],unknown,data[3])[0],model(data[0],data[1],empty,data[3])[0])
        params={k:jax.numpy.asarray(v.detach().numpy()) for k,v in model.state_dict().items()}
        actual=jax.jit(forward)(params,*(jax.numpy.asarray(t.numpy()) for t in data))
        for a,b in zip(actual,before):np.testing.assert_allclose(np.asarray(a),b.detach().numpy(),atol=.02,rtol=.02)


if __name__=='__main__':unittest.main()
