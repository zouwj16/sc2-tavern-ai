"""Exact typed hero memories, sharing existing unit/card/upgrade embeddings."""
import numpy as np

ENCODING='rich-countdense-menu-roles-rewards-heroes63'
BASE=459
STOCK=301
OFFER_ROWS=5
OFFER_FIELDS=3  # kind, template/upgrade ID, cost


def size(unit_count):
    return unit_count+STOCK+OFFER_ROWS*OFFER_FIELDS


def rows(state, metadata):
    ids=metadata.arrays['policy_unit_ids'];index=metadata.arrays['policy_unit_index']
    out=np.zeros(size(len(ids)),np.int32)
    inventory=([u.type for u in state.temporary_units if not u.phantom]
               if state.hero in ('干扰者','王虫') else state.hero_units)
    for name in inventory:
        if not name:continue
        unit=int(index[metadata.units[name]])
        if not unit:raise ValueError('Science unit is outside the policy vocabulary: '+name)
        out[unit]+=1
    for template in state.hero_stock:out[len(ids)+template]+=1
    for i,offer in enumerate(state.hero_offers):
        out[len(ids)+STOCK+3*i:len(ids)+STOCK+3*i+3]=state.hero_catalog[offer]
    return out


def torch_encode(model,templates):
    import torch
    p=model.count_unit.num_embeddings
    science=templates[:,BASE+1:BASE+p].float()
    stock=templates[:,BASE+p+1:BASE+p+STOCK].float()
    def pool(counts,weights):
        return torch.cat((counts/counts.sum(-1,keepdim=True).clamp_min(1)@weights,
                          (torch.log1p(counts)*.2)@weights),-1)
    offers=templates[:,BASE+p+STOCK:BASE+size(p)].reshape(-1,OFFER_ROWS,3)
    kind,value,cost=offers.unbind(-1)
    encoded=model.template(torch.where(kind==1,value,0))+model.upgrade(torch.where(kind==3,value,0))
    scalars=torch.stack((kind==1,kind==3,torch.log1p(cost.float())*.2,kind!=0),-1).to(encoded.dtype)
    data=torch.cat((pool(science,model.count_unit.weight[1:]),pool(stock,model.template.weight[1:]),
                    torch.cat((encoded,scalars),-1).flatten(1)),-1)
    return model.hero_memory_projection(torch.tanh(model.hero_memory_encoder(data)))


def jax_encode(params,templates,embed,linear):
    import jax.numpy as jnp
    p=params['count_unit.weight'].shape[0]
    science=templates[:,BASE+1:BASE+p].astype(jnp.float32)
    stock=templates[:,BASE+p+1:BASE+p+STOCK].astype(jnp.float32)
    def pool(counts,weights):
        w=weights.astype(jnp.bfloat16)
        return jnp.concatenate(((counts/jnp.maximum(counts.sum(-1,keepdims=True),1)).astype(jnp.bfloat16)@w,
                                (jnp.log1p(counts)*.2).astype(jnp.bfloat16)@w),-1)
    offers=templates[:,BASE+p+STOCK:BASE+size(p)].reshape(-1,OFFER_ROWS,3)
    kind,value,cost=(offers[:,:,i] for i in range(3))
    encoded=(embed(params['template.weight'],jnp.where(kind==1,value,0))+embed(params['upgrade.weight'],jnp.where(kind==3,value,0))).astype(jnp.bfloat16)
    scalars=jnp.stack((kind==1,kind==3,jnp.log1p(cost.astype(jnp.float32))*.2,kind!=0),-1).astype(jnp.bfloat16)
    data=jnp.concatenate((pool(science,params['count_unit.weight'][1:]),pool(stock,params['template.weight'][1:]),
                          jnp.concatenate((encoded,scalars),-1).reshape(-1,OFFER_ROWS*36)),-1)
    return linear(jnp.tanh(linear(data,'hero_memory_encoder')),'hero_memory_projection')
