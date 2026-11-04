"""Measured pre-update diagnostics, separate from the live optimizer log."""
import math


def initial_metrics(diagnostics, config):
    values = {k: float(diagnostics[k]) for k in
              ('policy_kl', 'hard_ce', 'teacher_entropy', 'value_mse', 'action_agreement')
              if k in diagnostics and math.isfinite(float(diagnostics[k]))}
    if not values:
        raise ValueError('No measured initial diagnostics')
    row = dict(update=0, steps=0, seconds=0., training_seconds=0.,
               training_kind='supervised-distillation', initial_metrics_protocol='preupdate-first-rollout-v1',
               diagnostic_scope='first rollout fixed sample, before any optimizer update',
               learning_rate=config['learning_rate'], value_weight=config.get('value_weight', .5),
               distillation_loss_protocol='kl-hard-ce-value-v1')
    # At initialization both diagnostics refer to the first measured rollout;
    # later sample_* points use the current learning batch instead.
    row.update({prefix+k: v for prefix in ('sample_', 'fixed_') for k, v in values.items()})
    if 'supervised_loss' in diagnostics:
        loss = float(diagnostics['supervised_loss'])
    elif (config.get('temperature', 1.) == 1. and config.get('error_weight', 1.) == 1.
          and {'policy_kl', 'hard_ce', 'value_mse'} <= values.keys()):
        hard = config.get('hard_weight', .25)
        loss = (1-hard)*values['policy_kl']+hard*values['hard_ce']+row['value_weight']*values['value_mse']
        row['loss_source'] = 'reconstructed from measured KL, hard CE and normalized value MSE'
    else:
        loss = None
    if loss is not None and math.isfinite(loss):
        row.update(loss=loss, supervised_loss=loss)
    return row
