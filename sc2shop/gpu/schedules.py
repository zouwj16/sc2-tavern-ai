"""Scalar schedules evaluated once per optimizer update."""
import math


def reference_coefficient(profile, seconds):
    """Keep a fixed anchor unless a positive decay duration is requested."""
    duration=profile.get('reference_kl_decay_seconds',0.)
    return profile['reference_kl_coef'] * (max(0.,1.-seconds/duration) if duration else 1.)


def learning_rate(profile, seconds, duration):
    start = profile['lr']
    end = profile.get('lr_final', start)
    progress = min(1., max(0., seconds / duration))
    return start + (end - start) * progress


def entropy_coefficient(profile, seconds, duration):
    """Exponential decay over cumulative training time; absent endpoint is fixed."""
    start = profile['entropy']
    end = profile.get('entropy_final', start)
    progress = min(1., max(0., seconds / duration))
    return start ** (1. - progress) * end ** progress


def distillation_learning_rate(config, cycles, seconds):
    """Keep cycle-budget experiments; time-budget runs decay over their hours."""
    limit=config.get('max_cycles')
    progress=cycles/limit if limit else seconds/(config['hours']*3600)
    rate=config['learning_rate']
    mode=config.get('learning_rate_decay', 'step')
    if mode=='exponential':
        final=config.get('learning_rate_final', 2e-5)
        if any(type(x) not in (int,float) or not math.isfinite(x) or x<=0 for x in (rate,final)):
            raise ValueError('Exponential distillation rates must be finite positive numbers')
        progress=min(1.,max(0.,progress))
        if progress==0:return rate
        if progress==1:return final
        return rate*(final/rate)**progress
    if mode!='step':raise ValueError('Unknown distillation learning-rate decay: '+str(mode))
    for fraction,value in config.get('learning_rate_schedule',[]):
        if progress>=fraction:rate=value
    return rate
