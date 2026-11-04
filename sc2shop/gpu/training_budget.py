"""Saved active-time budgets; the annealing horizon remains independent."""
import math
import os
from pathlib import Path
import time


def remaining_plan(config, saved, status, control=None, receipt=None):
    used = float(saved['training_seconds'])
    total = float(config.get('resume_total_training_seconds',
                             status.get('target_training_seconds') or config['hours']*3600))
    published = (control or {}).get('parameters', {}).get('deadline')
    # Preserve a later explicit hot extension without counting downtime as an extension.
    baseline = config.get('deadline', config.get('resume_deadline'))
    if receipt and receipt.get('checkpoint') == config.get('resume_checkpoint', config.get('continuation')):
        baseline = receipt['deadline']
    if baseline is not None and published is not None:
        total += published-baseline
    elif published is not None and status.get('heartbeat') and status.get('phase') != 'completed':
        total = max(total, float(status.get('training_seconds', used))+published-status['heartbeat'])
    if not math.isfinite(used) or not math.isfinite(total) or used < 0 or total <= 0:
        raise ValueError('Invalid checkpoint training time or total budget')
    return dict(total_seconds=total, checkpoint_training_seconds=used,
                remaining_seconds=max(0., total-used), checkpoint_update=saved.get('update'),
                previous_deadline=status.get('deadline'))


def activate(run, config, used):
    """Anchor once at the learner's active clock, after restore/setup, before training."""
    from sc2shop.launching.gpu import read, write
    from scripts.training.training_control import publish
    run = Path(run)
    control = read(run/'training_control.json') if (run/'training_control.json').exists() else dict(revision=0, parameters={})
    if (run/'auto_recovery/user_stop.json').exists():
        return control['parameters'].get('deadline', time.time())
    total = config['resume_total_training_seconds']
    remaining = max(0., total-used)
    started = time.time(); deadline = started+remaining
    publish(run, {'deadline': deadline}, expected_revision=control['revision'])
    receipt = dict(pid=os.getpid(), activated_at=started, deadline=deadline, total_seconds=total,
                   checkpoint_training_seconds=used, remaining_seconds=remaining,
                   checkpoint=config.get('resume_checkpoint', config.get('continuation')),
                   annealing_hours=config['hours'])
    write(run/'resume_budget_clock.json', receipt)
    verification = run/'resume_verification.json'
    if verification.exists():
        state = read(verification); state['deadline'] = deadline; write(verification, state)
    process = run/'continuation_process.json'
    if process.exists():
        state = read(process)
        if state['pid'] == os.getpid():
            state['deadline'] = deadline; write(process, state)
    return deadline
