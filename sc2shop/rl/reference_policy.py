"""Reference-policy constraints require an explicit distilled mixed-policy task."""
import json
from pathlib import Path

PURPOSE = 'distilled-mixed-policy-finetune'


def validate(profile):
    if profile.get('reference_kl_coef', 0) and (
            profile.get('reference_kl_purpose') != PURPOSE or profile.get('hero')):
        raise ValueError('Reference KL is allowed only for explicit distilled mixed-policy RL fine tuning; '
                         'all other training must set reference_kl_coef=0')


def validate_source(profile, checkpoint):
    validate(profile)
    if profile.get('reference_kl_coef', 0):
        scales = checkpoint.get('router_scales')
        if scales is None or len(scales) != 4:
            raise ValueError('Reference KL fine tuning requires a distilled mixed-policy checkpoint '
                             'with four router_scales')


def run_profile(run):
    """Read task identity from the frozen launch, never infer it from run names."""
    run = Path(run)
    launch = json.loads((run/'launch.json').read_text('utf8'))
    config = json.loads((Path(launch['runtime'])/'configs/training/launch-gpu-rl.json').read_text('utf8'))
    return dict(config['environment'])


def validate_resume(run, profile):
    """An explicit zero override also corrects an older frozen nonzero baseline."""
    control = Path(run)/'training_control.json'
    parameters = json.loads(control.read_text('utf8'))['parameters'] if control.exists() else {}
    validate(dict(profile, **parameters))
