"""JAX supervised updates for the device environment's new policy structure."""
import jax
import jax.numpy as jnp
from .jax_training import Learner, forward


def objective(params, data, index, temperature=1., hard_weight=.25, value_weight=0., gradient_buckets=0,
              value_std=1., error_weight=1., error_margin=.1, *, specialist_hard_weight=None,
              specialist_hero_ids=()):
    """Soft KL to the teacher policy, optional hard argmax CE, and teacher-value regression.

    The value term is measured in teacher-value standard deviations, so its
    weight is comparable across reward scales; the critic still predicts raw
    returns for PPO.
    """
    features,templates,units,mask,teacher_logits,teacher_values=data
    logits,value=forward(params,features[index],templates[index],units[index],mask[index],gradient_buckets)
    target=jax.nn.softmax(teacher_logits[index]/temperature)
    target_logp=jax.nn.log_softmax(teacher_logits[index]/temperature)
    logp=jax.nn.log_softmax(logits/temperature)
    soft=(target*(target_logp-logp)).sum(-1)*temperature**2
    action=teacher_logits[index].argmax(-1)
    hard=-jnp.take_along_axis(jax.nn.log_softmax(logits),action[:,None],1).squeeze(-1)
    if specialist_hard_weight is not None:
        hero_features=features[index,1].astype(jnp.float32)
        hero_ids=jnp.rint(jnp.expm1(hero_features*5)).astype(jnp.int32)
        specialist=jnp.isin(hero_ids,jnp.asarray(specialist_hero_ids,dtype=jnp.int32))
        hard_weight=jnp.where(specialist,specialist_hard_weight,hard_weight)
    weights=error_weights(logits,teacher_logits[index],error_weight,error_margin)
    policy=((1-hard_weight)*soft+hard_weight*hard)*weights
    value_loss=jnp.square((value-teacher_values[index])/value_std).mean() if value_weight else 0.
    return policy.mean()/weights.mean()+value_weight*value_loss


def error_weights(student_logits, teacher_logits, multiplier=1., margin=.1):
    """Bounded policy-only emphasis; teacher ties are not treated as hard errors."""
    chosen=student_logits.argmax(-1)
    target=jax.nn.softmax(teacher_logits)
    gap=target.max(-1)-jnp.take_along_axis(target,chosen[:,None],1).squeeze(-1)
    wrong=(chosen!=teacher_logits.argmax(-1)) & (gap>=margin)
    return jax.lax.stop_gradient(jnp.where(wrong,multiplier,1.))


def diagnostics(params, data, value_std):
    logits,value=forward(params,*data[:4])
    target=jax.nn.softmax(data[4]);target_logp=jax.nn.log_softmax(data[4])
    logp=jax.nn.log_softmax(logits)
    action=data[4].argmax(-1)
    return dict(policy_kl=(target*(target_logp-logp)).sum(-1).mean(),
        hard_ce=-jnp.take_along_axis(logp,action[:,None],1).mean(),
        teacher_entropy=-(target*target_logp).sum(-1).mean(),
        value_mse=jnp.square((value-data[5])/value_std).mean(),
        action_agreement=(logits.argmax(-1)==action).mean())


class DistillationLearner(Learner):
    def __init__(self, model, lr=1e-4, temperature=1., hard_weight=.25, value_weight=0., value_std=1.,
                 error_weight=1., error_margin=.1, *, specialist_hard_weight=None, specialist_hero_ids=()):
        if not 1 <= error_weight <= 4 or not 0 <= error_margin <= 1:
            raise ValueError('Error weighting must be bounded and use a probability margin')
        if specialist_hard_weight is not None and (not 0 <= specialist_hard_weight <= 1 or not specialist_hero_ids):
            raise ValueError('Specialist hard weight requires specialist teachers and a weight in [0, 1]')
        def distillation_loss(params,data,index,gradient_buckets=0):
            return objective(params,data,index,temperature,hard_weight,value_weight,gradient_buckets,value_std,
                             error_weight,error_margin,specialist_hard_weight=specialist_hard_weight,
                             specialist_hero_ids=specialist_hero_ids)
        def loss(params,data,index,_clip,_entropy,_value_coef,gradient_buckets=0):
            # Learner passes its PPO scalars positionally; distillation uses its own constants.
            return distillation_loss(params,data,index,gradient_buckets)
        super().__init__(model,lr=lr,loss_function=loss)
        self.temperature=temperature;self.hard_weight=hard_weight;self.value_weight=value_weight
        self.diagnose=jax.jit(lambda params,data:diagnostics(params,data,value_std))
        self.initial_objective=jax.jit(lambda params,data:distillation_loss(
            params,data,jnp.arange(data[0].shape[0])))

    def learn(self,data,indices,**kwargs):
        # Zero loss alone does not freeze a resumed critic with nonzero Adam moments.
        frozen={key:{k:v for k,v in getattr(self,key).items() if k.startswith('critic.')}
                for key in ('params','m','v')} if not self.value_weight else {}
        loss=super().learn(data,indices,**kwargs)
        for key,values in frozen.items():getattr(self,key).update(values)
        return loss


def student(env, architecture=None):
    from .structured_policy import make_policy
    # 1,640,330 parameters with the current vocabulary and descriptor schema.
    architecture=architecture or {}
    return make_policy(env.feature_count,len(env.metadata.units)+1,architecture.get('width',648),
        architecture['kind'][4:] if architecture.get('kind','').startswith('gpu-entity') else 'mlp',architecture.get('token_width',64),architecture.get('hero_count',64),
        ffn_width=architecture.get('ffn_width'),local_head_width=architecture.get('local_head_width')).to(env.state.device)
