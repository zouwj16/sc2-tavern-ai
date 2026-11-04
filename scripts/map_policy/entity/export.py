"""Fold immutable projections before Galaxy execution, preserving ordered roles.

This produces the new actor's tensors, not a legacy v4-compatible weight file.
Nonlinearities and hierarchical kind normalization remain runtime operations.
"""
from collections import OrderedDict
import torch
from .contract import validate


def frozen_tensors(state):
    contract=validate(state);d=contract['token_width'];g=contract['global_features']
    p={k:v.detach().float().cpu() for k,v in state['model'].items()}
    folded=OrderedDict()
    # Retain only dynamic transforms. The critic is unused by map argmax.
    for name,value in p.items():
        if name.startswith(('relations.','positions','final_norm.','readout.',
                            'kind_head.','kind_evidence','entity.2.','local_head.2.')):
            folded[name]=value
    template=p['template.weight']
    folded['shop.table']=torch.tanh(template@p['shop.weight'].T+p['shop.bias'])
    folded['board.template']=template@p['entity.0.weight'][:,191:223].T
    # Each position has independent columns; duplicate IDs and A/B order matter.
    for i in range(4):
        table=template@p['role_projection.weight'][:,i*32:(i+1)*32].T
        table[0]=0
        folded[f'board.role{i}']=table
    folded['board.features.weight']=p['entity.0.weight'][:,:127].contiguous()
    folded['board.features.bias']=p['entity.0.bias']
    for name,start in (('proportion',127),('log_count',159)):
        table=p['count_unit.weight']@p['entity.0.weight'][:,start:start+32].T
        table[0]=0
        folded['board.'+name]=table
    cw=p['choice.weight'][:,:32]
    folded['choice.template']=template@cw.T
    folded['choice.upgrade']=p['upgrade.weight']@cw.T
    for i in range(2):
        folded[f'choice.unit{i}']=p['unit.weight']@p['option_unit.weight'][:,i*8:(i+1)*8].T@cw.T
    folded['choice.features.weight']=p['choice.weight'][:,32:].contiguous()
    folded['choice.features.bias']=p['choice.bias']
    folded['context.hero']=p['hero.weight']@p['context.weight'][:,g:g+32].T
    folded['context.purpose']=p['purpose.weight']@p['context.weight'][:,g:g+32].T
    folded['context.features.weight']=p['context.weight'][:,:g].contiguous()
    folded['context.features.bias']=p['context.bias']
    folded['context.packs.weight']=p['context.weight'][:,g+32:].contiguous()
    if contract.get('pending_rewards'):
        folded['reward.template']=template@p['reward_encoder.weight'][:,:32].T
        folded['reward.features.weight']=p['reward_encoder.weight'][:,32:].contiguous()
        folded['reward.features.bias']=p['reward_encoder.bias']
        folded['reward.projection.weight']=p['reward_projection.weight']
        folded['reward.projection.bias']=p['reward_projection.bias']
    if contract.get('hero_memories'):
        w=p['hero_memory_encoder.weight']
        for name,embedding,start in [('science.proportion',p['count_unit.weight'],0),
                                     ('science.log_count',p['count_unit.weight'],32),
                                     ('stock.proportion',template,64),('stock.log_count',template,96)]:
            folded['memory.'+name]=embedding@w[:,start:start+32].T
        for i in range((w.shape[1]-128)//36):
            start=128+36*i
            folded[f'memory.offer{i}.template']=template@w[:,start:start+32].T
            folded[f'memory.offer{i}.upgrade']=p['upgrade.weight']@w[:,start:start+32].T
            folded[f'memory.offer{i}.features']=w[:,start+32:start+36].contiguous()
        folded['memory.bias']=p['hero_memory_encoder.bias']
        folded['memory.projection.weight']=p['hero_memory_projection.weight']
        folded['memory.projection.bias']=p['hero_memory_projection.bias']
    for i,name in enumerate(('readout','token','global')):
        folded['head.'+name+'.weight']=p['local_head.0.weight'][:,i*d:(i+1)*d].contiguous()
    folded['head.kind']=p['kind_embedding.weight']@p['local_head.0.weight'][:,3*d:].T
    folded['head.bias']=p['local_head.0.bias']
    return folded


def export(state):
    contract=validate(state);tensors=frozen_tensors(state)
    offsets={};shapes={};quantized=[]
    for name,value in tensors.items():
        q=(value.double()*4096).round().to(torch.int64)
        if not torch.isfinite(value).all() or q.abs().max()>=2**31:
            raise ValueError('Q12 overflow: '+name)
        offsets[name]=sum(v.numel() for v in quantized)
        shapes[name]=list(value.shape);quantized.append(q.flatten().to(torch.int32))
    values=torch.cat(quantized)
    report=dict(format='entity-roleids-galaxy-q12-v1',contract=contract,
        source_parameters=state['architecture']['parameters'],stored_values=values.numel(),offsets=offsets,shapes=shapes,
        source_update=state.get('update'),source_sha256=state.get('source_sha256'),
        quantization='Q12 nearest-even; integer runtime parity must be checked separately',
        folds=['shop affine+tanh','ordered role projections','unit count projections',
               'choice template/upgrade/unit projections','hero/purpose context','split action head'],
        omitted=['critic'],game_ready=False)
    return values,report
