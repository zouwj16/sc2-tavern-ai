"""One-time critic fitting from completed policy episodes, without TD targets."""
import time


def completed_returns(rewards, dones):
    import torch
    returns=torch.empty_like(rewards);carry=torch.zeros_like(rewards[0])
    for i in range(len(rewards)-1,-1,-1):
        carry=rewards[i]+carry*(~dones[i]);returns[i]=carry
    alive=torch.cat((torch.ones_like(dones[:1]),~dones[:-1]),0)
    return returns,alive & dones.any(0)[None]


def fit(trainer, profile, config, build, elapsed, emit):
    import torch
    import jax
    import numpy as np
    from .runtime import DeviceStorage
    from .evaluation import device_options
    from sc2shop.native.rules import default_packs
    started=time.perf_counter();batch=1024;horizon=640;minibatch=16384
    policy_before={k:v.detach().cpu().clone() for k,v in trainer.model.state_dict().items() if not k.startswith('critic.') or k=='critic.bins'}
    device=DeviceStorage(batch,build,pool_copies=profile['live_rules_effective']['pool_copies'],
                         training=True,**device_options(profile))
    seeds=np.arange(batch,dtype=np.int64)+config['seed']+10000000
    from .hero_scope import balanced_heroes
    device.reset(torch.as_tensor(seeds,device='cuda'),torch.tensor(balanced_heroes(profile,batch),device='cuda',dtype=torch.int32),
        torch.tensor([sum(1<<p for p in default_packs(int(s))) for s in seeds],device='cuda',dtype=torch.int32))
    observations=device.allocate_observation((horizon,))
    rewards=torch.empty((horizon,batch),device='cuda');dones=torch.empty((horizon,batch),device='cuda',dtype=torch.bool)
    for i in range(horizon):
        observation=tuple(x[i] for x in observations);device.observe(observation)
        logits,_=trainer.policy(*observation)
        actions=torch.multinomial(logits.softmax(-1),1).squeeze(1)
        device.advance(actions,rewards[i],dones[i],autoreset=False)
    targets,valid=completed_returns(rewards,dones)
    environments=torch.arange(batch,device='cuda')[None].expand(horizon,-1)
    train_indices=torch.nonzero((valid & (environments%4!=0)).flatten()).squeeze(1)
    held_indices=torch.nonzero((valid & (environments%4==0)).flatten()).squeeze(1)
    held_indices=held_indices[torch.randint(len(held_indices),(minibatch,),device='cuda')]
    zero=torch.zeros(horizon*batch,device='cuda')
    tensors=(*(x.flatten(0,1) for x in observations),zero.long(),zero,zero,targets.flatten())
    data=tuple(jax.dlpack.from_dlpack(x) for x in tensors)
    held=jax.dlpack.from_dlpack(held_indices)
    y=targets.flatten()[held_indices]
    variance=float(y.var(unbiased=False));completed=int(dones[-1].sum())
    sampling_seconds=time.perf_counter()-started
    learner=trainer.learner;learner.reset_optimizer()
    def measure():
        value=learner.predict(learner.params,*(x[held] for x in data[:4]))[1]
        error=torch.utils.dlpack.from_dlpack(value)-y
        return dict(explained_variance=1-float(error.var(unbiased=False))/variance,
                    normalized_value_error=float(error.square().mean())/variance,
                    value_rmse=float(error.square().mean().sqrt()))
    before=measure();best_error=float('inf');best_params=learner.params;best_epoch=0
    learning_started=time.perf_counter()
    for epoch in range(32):
        order=train_indices[torch.randint(len(train_indices),(8,minibatch),device='cuda')]
        learner.learn(data,jax.dlpack.from_dlpack(order),value_only=True)
        measured=measure()
        if measured['normalized_value_error']<best_error:
            best_error=measured['normalized_value_error'];best_params=learner.params;best_epoch=epoch+1
        emit(dict(update=trainer.updates,steps=trainer.steps,training_seconds=elapsed(),seconds=elapsed(),
                  training_stage='critic_monte_carlo',policy_frozen=True,learning_rate=.001,entropy_coefficient=0.,
                  value_coefficient=1.,value_warmup_epoch=epoch+1,**measured))
    learner.params=best_params;learner.reset_optimizer();learner.copy_to_policy(trainer.model)
    unchanged=all(torch.equal(trainer.model.state_dict()[k].detach().cpu(),v) for k,v in policy_before.items())
    if not unchanged:raise RuntimeError('Policy parameters changed during Monte Carlo value warmup')
    report=dict(method='completed-episode-monte-carlo',completed_episodes=completed,
                truncated_episodes=batch-completed,training_rows=len(train_indices),held_rows=len(held_indices),
                sampling_seconds=sampling_seconds,learning_seconds=time.perf_counter()-learning_started,
                validation_setup_seconds=learning_started-started-sampling_seconds,
                policy_parameters_unchanged=unchanged,
                before=before,after=measure(),best_epoch=best_epoch,epochs=32)
    report['total_seconds']=time.perf_counter()-started
    return report
