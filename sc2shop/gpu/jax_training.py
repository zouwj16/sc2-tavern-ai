"""Optional JAX PPO learner over the CUDA rollout, with device-only exchange."""
import jax
import jax.numpy as jnp
from functools import partial


def embedding(table,ids):
    # Padding uses an out-of-range gather, whose backward drops the entry.
    # Masking an ordinary gather still scatters millions of zero gradients
    # into row zero and serializes those atomics at large batch sizes.
    return jnp.take(table,jnp.where(ids!=0,ids,table.shape[0]),axis=0,mode='fill',fill_value=0.)


@partial(jax.custom_vjp,nondiff_argnums=(2,))
def bucketed_embedding(table,ids,bucket_size):
    return embedding(table,ids)


def _embedding_forward(table,ids,bucket_size):
    return embedding(table,ids),(ids,table)


def _embedding_backward(bucket_size,residual,gradient):
    ids,table=residual
    indices=jnp.where(ids!=0,ids,table.shape[0]).reshape(-1)
    result=jax.ops.segment_sum(gradient.reshape(-1,table.shape[1]),indices,
                               num_segments=table.shape[0],bucket_size=bucket_size)
    return result,None


bucketed_embedding.defvjp(_embedding_forward,_embedding_backward)


def forward(params, features, templates, units, mask, gradient_buckets=0, detach_critic=False, return_value_logits=False):
    batch=features.shape[0]
    embed=lambda table,ids:bucketed_embedding(table,ids,gradient_buckets) if gradient_buckets else embedding(table,ids)
    if 'entity.0.weight' in params:
        from .structured_policy import forward as structured_forward
        return structured_forward(params,features,templates,units,mask,embed,detach_critic,return_value_logits)
    cards=embed(params['template.weight'],templates).reshape(batch,-1)
    embedded=embed(params['unit.weight'],units)
    if units.shape[1]==28:
        x=jnp.concatenate((features,cards,embedded.reshape(batch,-1)),1)
    else:
        embedded=embedded.reshape(batch,7,200,8)
        count=jnp.maximum((units.reshape(batch,7,200)!=0).sum(2),1)[...,None]
        mean=embedded.sum(2)/count
        ordered=embedded[:,:,:4].reshape(batch,7,32)
        x=jnp.concatenate((features,cards,jnp.concatenate((mean,ordered),2).reshape(batch,-1)),1)
    def linear(x,name):
        weight=params[name+'.weight'];bias=params[name+'.bias']
        # Align GEMMs to tensor-core tiles without changing checkpoint shapes.
        inputs=(-weight.shape[1])%64;outputs=(-weight.shape[0])%64
        x=jnp.pad(x.astype(jnp.bfloat16),((0,0),(0,inputs)))
        weight=jnp.pad(weight.astype(jnp.bfloat16),((0,outputs),(0,inputs)))
        return (x@weight.T)[:,:bias.shape[0]]+bias.astype(jnp.bfloat16)
    hidden=jnp.tanh(linear(x,'body.0'))
    hidden=jnp.tanh(linear(hidden,'body.2'))
    logits=linear(hidden,'actor').astype(jnp.float32)
    value=linear(jax.lax.stop_gradient(hidden) if detach_critic else hidden,'critic').astype(jnp.float32).squeeze(-1)
    return jnp.where(mask,logits,-1e9),value


def hierarchical_entropy(logp, mask, types, membership):
    """CPU learner semantics: conditional entropy cannot bias kind probabilities."""
    kind=(jnp.exp(logp)*mask)@membership
    legal=mask.astype(logp.dtype)@membership>0
    log_kind=jnp.where(legal,jnp.log(jnp.maximum(kind,1e-30)),0.)
    conditional=jnp.where(mask,logp-log_kind[:,types],0.)
    within=(-(jnp.exp(conditional)*mask)*conditional)@membership
    return -(kind*log_kind).sum(-1)+(jax.lax.stop_gradient(kind)*within).sum(-1)


def distributional_value_loss(value_logits, targets, bins):
    """Cross-entropy against exact value-space two-hot targets on symlog-spaced bins."""
    bins=jax.lax.stop_gradient(bins).astype(jnp.float32)
    clipped=jnp.clip(targets.astype(jnp.float32),bins[0],bins[-1])
    upper=jnp.clip(jnp.searchsorted(bins,clipped,side='right'),1,bins.shape[0]-1)
    lower=upper-1
    low_val=bins[lower]
    high_val=bins[upper]
    weight_upper=(clipped-low_val)/jnp.maximum(high_val-low_val,1e-8)
    weight_lower=1.-weight_upper
    log_probs=jax.nn.log_softmax(value_logits.astype(jnp.float32),axis=-1)
    low_lp=jnp.take_along_axis(log_probs,lower[:,None],axis=1).squeeze(1)
    high_lp=jnp.take_along_axis(log_probs,upper[:,None],axis=1).squeeze(1)
    return -(weight_lower*low_lp+weight_upper*high_lp).mean()


def objective_with_statistics(params, data, index, clip, entropy_coef, value_coef, gradient_buckets=0, entropy_structure=None, detach_critic=False, reference_coef=None, reference_logp=None, reference_stride=1):
    features,templates,units,mask,actions,old,advantage,returns=data[:8]
    if 'critic.bins' in params:
        logits,value,value_logits=forward(params,features[index],templates[index],units[index],mask[index],gradient_buckets,detach_critic,return_value_logits=True)
        value_loss=distributional_value_loss(value_logits,returns[index],params['critic.bins'])
    else:
        logits,value=forward(params,features[index],templates[index],units[index],mask[index],gradient_buckets,detach_critic)
        value_loss=.5*jnp.square(value-returns[index]).mean()
    lp=jax.nn.log_softmax(logits)
    selected=jnp.take_along_axis(lp,actions[index,None],1).squeeze(1)
    delta=selected-old[index];ratio=jnp.exp(delta)
    policy=-jnp.minimum(ratio*advantage[index],jnp.clip(ratio,1-clip,1+clip)*advantage[index]).mean()
    entropy=(-(jnp.exp(lp)*lp).sum(-1) if entropy_structure is None else
             hierarchical_entropy(lp,mask[index],*entropy_structure)).mean()
    # Same estimators as the CPU learner, at this minibatch's pre-step parameters.
    statistics=jax.lax.stop_gradient(jnp.stack((policy,value_loss,entropy,(ratio-1-delta).mean(),(jnp.abs(ratio-1)>clip).mean())))
    loss=policy+value_coef*value_loss-entropy_coef*entropy
    if reference_coef is not None:
        reference=data[8][index] if reference_logp is None else reference_logp
        # A zero scheduled coefficient disables both anchor work and its
        # diagnostic; retain the anchor parameters for hot reactivation.
        reference_loss=jax.lax.cond(reference_coef!=0,
            lambda: (jnp.exp(reference)*(reference-lp[::reference_stride])).sum(-1).mean(),
            lambda: jnp.array(0.,lp.dtype))
        loss=loss+reference_coef*reference_loss
        statistics=jnp.append(statistics,jax.lax.stop_gradient(reference_loss))
    return loss,statistics


# Per-minibatch scan outputs; the last one is the pre-clip gradient norm.
STATISTICS=('policy_loss','value_loss','entropy','kl','clip_fraction','grad_norm')
# Device-resident scalars read inside the compiled update, in this order. The
# reference coefficient exists only when the reference anchor is enabled.
HYPERPARAMETERS=('lr','clip','entropy','value_coef','max_grad_norm','reference_kl_coef')


def microbatch_mean(evaluate, indices):
    """Accumulate before clipping/Adam without materializing a gradient stack."""
    (loss, statistics), gradient = evaluate(indices[0])
    def add(carry, index):
        loss_sum, statistics_sum, gradient_sum = carry
        (loss, statistics), gradient = evaluate(index)
        return (loss_sum + loss, statistics_sum + statistics,
                jax.tree.map(jnp.add, gradient_sum, gradient)), None
    (loss, statistics, gradient), _ = jax.lax.scan(add, (loss, statistics, gradient), indices[1:])
    count = indices.shape[0]
    return (loss / count, statistics / count), jax.tree.map(lambda g:g / count, gradient)


def objective(params, data, index, clip, entropy_coef, value_coef, gradient_buckets=0):
    return objective_with_statistics(params,data,index,clip,entropy_coef,value_coef,gradient_buckets)[0]


PREDICT_CHUNK=2048


def predict_forward(params, features, templates, units, mask):
    batch=features.shape[0]
    if batch>PREDICT_CHUNK and batch%PREDICT_CHUNK==0:
        # Chunk large rollouts so intermediate transformer activations fit in L2 cache and cut peak VRAM.
        chunks=batch//PREDICT_CHUNK
        logits,value=jax.lax.map(lambda xs:forward(params,*xs),(
            features.reshape(chunks,PREDICT_CHUNK,-1),
            templates.reshape(chunks,PREDICT_CHUNK,-1),
            units.reshape(chunks,PREDICT_CHUNK,-1),
            mask.reshape(chunks,PREDICT_CHUNK,-1),
        ))
        return logits.reshape(batch,-1),value.reshape(batch)
    return forward(params,features,templates,units,mask)


class Learner:
    def __init__(self, model, lr=2e-5, clip=.2, entropy=.02, value_coef=.5, gradient_buckets=0, loss_function=objective, hierarchical_entropy=False, detach_critic=False, reference_enabled=False, reference_stride=1, microbatch=0):
        self.params={name:jax.dlpack.from_dlpack(value.detach()).copy() for name,value in model.state_dict().items()}
        self.m=jax.tree.map(jnp.zeros_like,self.params)
        self.v=jax.tree.map(jnp.zeros_like,self.params)
        self.step=jnp.array(0,dtype=jnp.int32)
        self.predict=jax.jit(predict_forward)
        self.hyper=jnp.array([lr,clip,entropy,value_coef,.5],dtype=jnp.float32)
        self.reference_enabled=reference_enabled
        if reference_enabled:self.hyper=jnp.append(self.hyper,0.)
        self.reference_params=None
        self.statistic_names=STATISTICS[:-1]+('reference_kl_loss','grad_norm') if reference_enabled else STATISTICS
        entropy_structure=None
        if hierarchical_entropy:
            from .structured_policy import action_layout
            types=jnp.array(action_layout()[0],dtype=jnp.int32)
            entropy_structure=(types,jax.nn.one_hot(types,int(types.max())+1))
        self.target_kl=jnp.array(jnp.inf,dtype=jnp.float32)
        def update(params,m,v,step,data,indices,hyper,reference_params=None,target_kl=jnp.inf,*,value_only=False):
            lr,clip,entropy,value_coef,max_grad_norm=hyper[:5]
            def body(carry,index):
                params,m,v,step=carry
                def evaluate(index):
                    if value_only:
                        def critic_loss(parameters):
                            frozen={k:v if k.startswith('critic.') else jax.lax.stop_gradient(v) for k,v in parameters.items()}
                            if 'critic.bins' in frozen:
                                logits,value,value_logits=forward(frozen,*(x[index] for x in data[:4]),return_value_logits=True)
                                loss=distributional_value_loss(value_logits,data[7][index],frozen['critic.bins'])
                            else:
                                logits,value=forward(frozen,*(x[index] for x in data[:4]))
                                loss=.5*jnp.square(value-data[7][index]).mean()
                            lp=jax.nn.log_softmax(logits)
                            # The policy is frozen: ratio is exactly one, so KL and clipping are zero.
                            statistics=jnp.stack((-data[6][index].mean(),loss,-(jnp.exp(lp)*lp).sum(-1).mean(),0.,0.))
                            if reference_enabled:statistics=jnp.append(statistics,0.)
                            return loss,jax.lax.stop_gradient(statistics)
                        (loss,statistics),gradient=jax.value_and_grad(critic_loss,has_aux=True)(params)
                    elif loss_function is objective:
                        batch_data,batch_index=data,index;reference=None
                        if reference_enabled:
                            # Keep reference activations and logits local to this minibatch.
                            # Mapping over the full rollout can copy its multi-GB input.
                            batch_data=tuple(x[index] for x in data)
                            # Explicitly disabling the anchor skips its forward
                            # without host reads or recompilation.
                            reference=jax.lax.cond(hyper[5]!=0,
                                lambda:jax.lax.stop_gradient(jax.nn.log_softmax(forward(reference_params,*(x[::reference_stride] for x in batch_data[:4]))[0])),
                                lambda:jnp.zeros_like(batch_data[3][::reference_stride],dtype=jnp.float32))
                            batch_index=jnp.arange(index.shape[0])
                        (loss,statistics),gradient=jax.value_and_grad(objective_with_statistics,has_aux=True)(
                            params,batch_data,batch_index,clip,entropy,value_coef,gradient_buckets,entropy_structure,detach_critic,
                            hyper[5] if reference_enabled else None,reference,reference_stride)
                    else:
                        loss,gradient=jax.value_and_grad(loss_function)(params,data,index,clip,entropy,value_coef,gradient_buckets)
                        statistics=jnp.full(5,jnp.nan)
                    return (loss,statistics),gradient
                if microbatch:
                    (loss,statistics),gradient=microbatch_mean(evaluate,index.reshape(-1,microbatch))
                else:
                    (loss,statistics),gradient=evaluate(index)
                norm=jnp.sqrt(sum(jnp.square(x).sum() for x in jax.tree.leaves(gradient)))
                statistics=jnp.append(statistics,norm)
                factor=jnp.minimum(1.,max_grad_norm/(norm+1e-6))
                gradient=jax.tree.map(lambda g:g*factor,gradient)
                accepted=jnp.array(True) if value_only or loss_function is not objective else statistics[3]<=target_kl
                def apply(carry):
                    params,m,v,step=carry
                    m=jax.tree.map(lambda old,g:.9*old+.1*g,m,gradient)
                    v=jax.tree.map(lambda old,g:.999*old+.001*g*g,v,gradient)
                    step=step+1
                    rate=1e-3 if value_only else lr
                    params=jax.tree.map(lambda p,m,v:p-(rate/(1-.9**step))*m/(jnp.sqrt(v/(1-.999**step))+1e-5),params,m,v)
                    return params,m,v,step
                return jax.lax.cond(accepted,apply,lambda c:c,carry),(loss,statistics,accepted,jnp.array(True))
            def gated(carry,index):
                state,active=carry
                empty=(jnp.array(0.,jnp.float32),jnp.zeros(len(self.statistic_names),jnp.float32),jnp.array(False),jnp.array(False))
                state,result=jax.lax.cond(active,lambda c:body(c,index),lambda c:(c,empty),state)
                return (state,active & result[2]),result
            (state,_),results=jax.lax.scan(gated,((params,m,v,step),jnp.array(True)),indices)
            return state,results
        self.update=jax.jit(update)
        self.value_update=jax.jit(partial(update,value_only=True))

        def exit_step(params, m, v, step, data, indices, exit_lr, max_grad_norm, exit_target_kl):
            features, templates, units, mask, target_probs = data
            def body(carry, index):
                params, m, v, step = carry
                def exit_loss(parameters):
                    frozen = {k: jax.lax.stop_gradient(val) if k.startswith('critic.') else val for k, val in parameters.items()}
                    logits, _ = forward(frozen, features[index], templates[index], units[index], mask[index], gradient_buckets, detach_critic)
                    lp = jax.nn.log_softmax(logits)
                    target = target_probs[index]
                    target_log = jnp.where(target > 0, jnp.log(jnp.maximum(target, 1e-30)), 0.)
                    kl = (target * (target_log - lp)).sum(-1).mean()
                    return kl, jax.lax.stop_gradient(lp)
                (kl, old_lp), gradient = jax.value_and_grad(exit_loss, has_aux=True)(params)
                norm = jnp.sqrt(sum(jnp.square(x).sum() for x in jax.tree.leaves(gradient)))
                factor = jnp.minimum(1., max_grad_norm / (norm + 1e-6))
                gradient = jax.tree.map(lambda g: g * factor, gradient)
                next_step = step + 1
                bc1 = 1. - .9 ** next_step
                bc2 = 1. - .999 ** next_step
                next_m = {k: m[k] if k.startswith('critic.') else .9 * m[k] + .1 * gradient[k] for k in params}
                next_v = {k: v[k] if k.startswith('critic.') else .999 * v[k] + .001 * gradient[k] * gradient[k] for k in params}
                next_params = {k: params[k] if k.startswith('critic.') else params[k] - (exit_lr / bc1) * next_m[k] / (jnp.sqrt(next_v[k] / bc2) + 1e-5) for k in params}
                new_logits, _ = forward(next_params, features[index], templates[index], units[index], mask[index], gradient_buckets, detach_critic)
                new_lp = jax.nn.log_softmax(new_logits)
                step_kl = (jnp.exp(old_lp) * (old_lp - new_lp)).sum(-1).mean()
                accepted = step_kl <= exit_target_kl
                next_state = jax.lax.cond(accepted, lambda _: (next_params, next_m, next_v, next_step), lambda _: carry, None)
                return next_state, (kl, step_kl, norm, accepted)
            state, results = jax.lax.scan(body, (params, m, v, step), indices)
            return state, results
        self.exit_update = jax.jit(exit_step)

    def set_hyper(self, **values):
        """Overwrite named scalars of ``hyper`` without recompiling the update."""
        size=self.hyper.shape[0]
        for name,value in values.items():
            index=HYPERPARAMETERS.index(name)
            if index>=size:raise ValueError(name+' needs reference_enabled=True')
            self.hyper=self.hyper.at[index].set(value)

    def reset_optimizer(self):
        self.m=jax.tree.map(jnp.zeros_like,self.params)
        self.v=jax.tree.map(jnp.zeros_like,self.params)
        self.step=jnp.array(0,dtype=jnp.int32)

    @staticmethod
    def data(trainer, advantage, returns):
        advantage=advantage.flatten()
        advantage=(advantage-advantage.mean())/(advantage.std(unbiased=False)+1e-8)
        tensors=(*[x.flatten(0,1) for x in trainer.obs],trainer.actions.flatten(),trainer.log_probs.flatten(),advantage,returns.flatten())
        return tuple(jax.dlpack.from_dlpack(x.detach()) for x in tensors)

    def learn(self, data, indices, *, value_only=False):
        update=self.value_update if value_only else self.update
        (self.params,self.m,self.v,self.step),(losses,statistics,accepted,attempted)=update(self.params,self.m,self.v,self.step,data,indices,self.hyper,self.reference_params,self.target_kl)
        # Device arrays; read only when logging. Mean over all executed
        # minibatches, matching the CPU learner's reported optimizer statistics.
        count=accepted.sum();denominator=jnp.maximum(count,1)
        self.last_statistics=dict(zip(self.statistic_names,jnp.where(accepted[:,None],statistics,0.).sum(0)/denominator))
        self.last_statistics.update(optimizer_batches=count,optimizer_samples=count*indices.shape[1],
            attempted_batches=attempted.sum(),kl_stopped=jnp.any(attempted & ~accepted),
            stop_kl=statistics[jnp.maximum(attempted.sum()-1,0),3],target_kl=self.target_kl)
        return losses[jnp.maximum(count-1,0)]

    def exit_learn(self, data, indices, *, lr, target_kl=.02):
        (self.params, self.m, self.v, self.step), (kls, step_kls, norms, accepted) = self.exit_update(
            self.params, self.m, self.v, self.step, data, indices,
            jnp.asarray(lr, dtype=jnp.float32), self.hyper[4], jnp.asarray(target_kl, dtype=jnp.float32))
        count = accepted.sum()
        denom = jnp.maximum(count, 1)
        return dict(
            exit_kl=jnp.where(accepted, kls, 0.).sum() / denom,
            exit_policy_kl=jnp.where(accepted, step_kls, 0.).sum() / denom,
            exit_grad_norm=jnp.where(accepted, norms, 0.).sum() / denom,
            exit_accepted_batches=count,
        )

    def copy_to_policy(self, model):
        import torch
        with torch.no_grad():
            for name,value in model.state_dict().items():
                value.copy_(torch.utils.dlpack.from_dlpack(self.params[name]))

    def checkpoint(self):
        import torch
        state=dict(params=self.params,m=self.m,v=self.v,step=self.step)
        if self.reference_enabled:state['reference_params']=self.reference_params
        return {name:jax.tree.map(lambda x:torch.utils.dlpack.from_dlpack(x).clone(),value)
                for name,value in state.items()}

    def restore(self, checkpoint):
        for name,value in checkpoint.items():
            # Torch state_dict is OrderedDict, whereas fresh JAX moments are
            # plain dicts. These mappings must share the same pytree structure.
            if name in ('params','m','v','reference_params'):value=dict(value)
            # Checkpoints are a host boundary. Let JAX own the transfer instead
            # of borrowing a temporary Torch CUDA allocation: Torch can reuse
            # that allocation before JAX's asynchronous copy has finished.
            restored=jax.tree.map(lambda x:jax.device_put(x.detach().cpu().numpy()),value)
            setattr(self,name,jax.block_until_ready(restored))


def trainer_class():
    """Import the optional framework only when this backend is selected."""
    from .training import Trainer
    import torch
    class JaxTrainer(Trainer):
        def __init__(self, env, jax_actor=False, gradient_buckets=0, hierarchical_entropy=False, detach_critic=False, reference_enabled=False, reference_stride=1, microbatch=0, **options):
            options['graph_learning']=False
            super().__init__(env,**options)
            self.learner=Learner(self.model,options.get('lr',2e-5),self.clip,self.entropy,self.value_coef,gradient_buckets,
                                 hierarchical_entropy=hierarchical_entropy,detach_critic=detach_critic,reference_enabled=reference_enabled,reference_stride=reference_stride,microbatch=microbatch)
            if jax_actor:self.forward=self.policy

        def policy(self, *observation):
            data=tuple(jax.dlpack.from_dlpack(x.detach()) for x in observation)
            return tuple(torch.utils.dlpack.from_dlpack(x) for x in self.learner.predict(self.learner.params,*data))

        def learn(self, advantage, returns, *, value_only=False):
            total=self.horizon*self.env.batch
            order=torch.stack([torch.randperm(total,device=self.env.state.device) for _ in range(self.epochs)])
            recorder=getattr(self,'fault_recorder',None)
            if recorder:
                with recorder.operation('optimizer.order'):recorder.record_order(order)
            order=jax.dlpack.from_dlpack(order).reshape(-1,self.minibatch)
            if recorder:
                with recorder.operation('optimizer.inputs'):data=self.learner.data(self,advantage,returns)
                with recorder.operation('optimizer.update'):loss=self.learner.learn(data,order,value_only=value_only)
                with recorder.operation('optimizer.policy_copy'):self.learner.copy_to_policy(self.model)
            else:
                loss=self.learner.learn(self.learner.data(self,advantage,returns),order,value_only=value_only)
                self.learner.copy_to_policy(self.model)
            self.updates+=1;self.steps+=total
            return torch.utils.dlpack.from_dlpack(loss)

        def checkpoint(self, *, device_worlds=False):
            result=super().checkpoint(device_worlds=device_worlds);result['jax_learner']=self.learner.checkpoint()
            return result

        def restore(self, checkpoint):
            super().restore(checkpoint);self.learner.restore(checkpoint['jax_learner'])
            self.learner.copy_to_policy(self.model)
    return JaxTrainer
