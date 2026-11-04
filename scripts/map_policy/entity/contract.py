"""Validate residual/intermediate widths and exact entity action coordinates."""
import torch
import re

KIND='gpu-entity-roleids-rich-countdense-menuvocab-legacy-3'
ENCODING='rich-countdense-menu-roles'
GPU_TO_NATIVE=tuple(range(63))+(85,86)
KINDS=tuple(range(4))+(4,)*8+(5,)*8+(6,)*7+(7,)*7+(8,)*7+(9,)*6+(10,)*6+(11,)*10+(12,13)
ROWS=(0,)*4+tuple(range(1,9))*2+tuple(range(15,22))*3+tuple(range(9,15))*2+tuple(range(22,32))+(0,0)


def native_action(action):
    if type(action) is not int or not 0<=action<65:
        raise ValueError('Expected a CUDA action in [0,64]')
    return GPU_TO_NATIVE[action]


def gpu_mask(native):
    if len(native)!=88:raise ValueError('Expected the native 88-slot action mask')
    if any(native[63:85]) or native[87]:
        raise ValueError('Native action is outside the 65-action student protocol')
    return [bool(native[i]) for i in GPU_TO_NATIVE]


def validate(state):
    a=state['architecture'];p=state['model'];d=a.get('token_width')
    match=re.fullmatch(r'gpu-entity-(heromem-)?(rewardids-)?roleids-rich-countdense-menuvocab-legacy-([1-3])',a.get('kind',''))
    memories=bool(match and match[1]);pending=bool(match and match[2])
    offer_rows=(p['hero_memory_encoder.weight'].shape[1]-128)//36 if memories else 4
    if offer_rows not in (4,5):raise ValueError('Unsupported Adun observation layout')
    expected_encoding=ENCODING+'-rewards' if pending else ENCODING
    if memories: expected_encoding+='-heroes63'
    heroes=a.get('hero_count') if memories else 49
    if memories and heroes not in (63,64):raise ValueError('Unsupported hero vocabulary')
    unit_count=len(a.get('count_unit_ids',[]))
    global_features=409 if memories else 390
    if not match or memories and not pending or type(d) is not int or not 16<=d<=128 or d%4 or (a.get('observation_encoding'),a.get('hero_count')) != (expected_encoding,heroes):
        raise ValueError('Unsupported entity student architecture')
    layers=int(match[3])
    ff=a.get('ffn_width',2*d);head=a.get('local_head_width',d)
    if type(ff) is not int or not 16<=ff<=2*d or type(head) is not int or not 16<=head<=d:
        raise ValueError('Unsupported entity intermediate width')
    shapes={
        'template.weight':(301,32),'unit.weight':(unit_count,8),'count_unit.weight':(unit_count,32),
        'hero.weight':(heroes+1,32),'purpose.weight':(27 if memories else 20,32),'upgrade.weight':(41,32),
        'option_unit.weight':(32,16),'role_projection.weight':(d,128),
        'positions':(32,d),'kind_embedding.weight':(14,16),'kind_evidence':(2,14),
    }
    linear={'entity.0':(d,223),'entity.2':(d,d),'shop':(d,32),'choice':(d,40),
            'context':(d,global_features+45),'readout.0':(d,5*d+4),'kind_head':(14,d),
            'local_head.0':(head,3*d+16),'local_head.2':(1,head),'critic':(1,d)}
    if pending:linear.update({'reward_encoder':(32,36),'reward_projection':(d,32)})
    if memories:linear.update({'hero_memory_encoder':(32,128+36*offer_rows),'hero_memory_projection':(d,32)})
    norms=['final_norm','readout.1']
    for i in range(layers):
        prefix=f'relations.{i}'
        linear.update({prefix+'.qkv':(3*d,d),prefix+'.proj':(d,d),
                       prefix+'.ff1':(ff,d),prefix+'.ff2':(d,ff)})
        norms += [prefix+'.norm1',prefix+'.norm2']
    for name,(rows,cols) in linear.items():
        shapes[name+'.weight']=(rows,cols);shapes[name+'.bias']=(rows,)
    for name in norms:
        shapes[name+'.weight']=shapes[name+'.bias']=(d,)
    if set(p)!=set(shapes):raise ValueError('Unexpected checkpoint tensor inventory')
    for name,shape in shapes.items():
        if tuple(p[name].shape)!=shape or not torch.isfinite(p[name]).all():
            raise ValueError('Invalid tensor: '+name)
    if a.get('parameters')!=sum(x.numel() for x in p.values()):
        raise ValueError('Parameter count mismatch')
    ids=a['count_unit_ids']
    if not 1<unit_count<255 or ids[0]!=0 or len(set(ids))!=unit_count or not memories and unit_count!=241:
        raise ValueError('Invalid exact unit vocabulary')
    return dict(features=global_features+969,global_features=global_features,board_features=95,descriptors=32,
                templates=(459 if pending else 59)+(unit_count+301+3*offer_rows if memories else 0),adun_offer_rows=offer_rows,pending_rewards=pending,hero_memories=memories,unit_counts=7*unit_count,policy_units=unit_count,menu_units=20,actions=65,heroes=heroes,
                token_width=d,tokens=32,layers=layers,ffn_width=ff,local_head_width=head,gpu_to_native=list(GPU_TO_NATIVE))
