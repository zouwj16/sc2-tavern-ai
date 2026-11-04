"""Exact future-card rows and lossless checkpoint expansion for new training."""
import copy

MIGRATION='pending-reward-ids-v1'
ENCODING='rich-countdense-menu-roles-rewards'
FIELDS=('template_id','remaining_rounds','check_timing','serial','arrival_round')
CAPACITY=80


def rows(state):
    result=[[0]*5 for _ in range(CAPACITY)]
    for timing,queue in enumerate((state.round_start_rewards,state.round_end_rewards),1):
        if len(queue)>40:raise ValueError('Reward queue exceeds engine capacity')
        for index,reward in enumerate(queue):
            if reward.kind=='greedy':
                template,remaining,serial=state.greedy_data[reward.payload]
                result[(timing-1)*40+index]=[template,remaining,timing,serial,state.round+remaining]
    return result


def migrate(checkpoint, *, reset_replay=False):
    import torch
    a=checkpoint['architecture'];old=checkpoint['model']
    if checkpoint.get('replay_history') is not None and not reset_replay:
        raise ValueError('Old replay has no pending-reward observations; pass --reset-replay to collect fresh rows')
    if a.get('observation_encoding')!='rich-countdense-menu-roles' or not a['kind'].startswith('gpu-entity-roleids-'):
        raise ValueError('Pending rewards require an ordered-role entity checkpoint')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261030)
        from .structured_policy import make_policy
        policy=make_policy(1359,3609,a.get('width',648),a['kind'][4:].replace('entity-','entity-rewardids-',1),a['token_width'],a['hero_count'],
            ffn_width=a.get('ffn_width'),local_head_width=a.get('local_head_width'),policy_units=old['count_unit.weight'].shape[0])
    added={k:v for k,v in policy.state_dict().items() if k not in old}
    assert set(added)=={'reward_encoder.weight','reward_encoder.bias','reward_projection.weight','reward_projection.bias'}
    result=dict(checkpoint,model=dict(old,**added))
    if reset_replay and result.get('replay_history') is not None:
        result.pop('replay_history')
        result['replay_resume']='fresh rows required by pending-reward observation migration'
    if 'jax_learner' in checkpoint:
        learner=dict(checkpoint['jax_learner'])
        for key in ('params','m','v','reference_params'):
            if key in learner:
                learner[key]=dict(learner[key],**{k:torch.zeros_like(v) if key in ('m','v') else v.clone() for k,v in added.items()})
        result['jax_learner']=learner
    if 'optimizer' in checkpoint:
        opt=copy.deepcopy(checkpoint['optimizer'])
        if len(opt['param_groups'])!=1:raise ValueError('Expected one optimizer parameter group')
        ids=opt['param_groups'][0]['params'];start=max(ids,default=-1)+1
        ids.extend(range(start,start+len(added)));result['optimizer']=opt
    result['architecture']=dict(a,kind=a['kind'].replace('gpu-entity-','gpu-entity-rewardids-',1),observation_encoding=ENCODING,
        parameters=sum(v.numel() for v in result['model'].values()))
    for name in ('applied_profile',):
        if name in checkpoint:result[name]=dict(checkpoint[name],gpu_observation_encoding=ENCODING)
    if 'gpu_live_control' in checkpoint:
        result['gpu_live_control']=copy.deepcopy(checkpoint['gpu_live_control'])
        result['gpu_live_control']['base']['gpu_observation_encoding']=ENCODING
    result['observation_migration']=dict(kind=MIGRATION,integer_shape=[80,5],fields=FIELDS,
        shared_embedding='template.weight',initialization='zero reward projection',
        existing_parameters_and_moments_preserved=True,worlds_and_rng_preserved=True)
    return result
