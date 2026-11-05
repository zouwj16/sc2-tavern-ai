"""Launch, resume and publisher boundaries for the mixed-policy-only KL rule."""
from pathlib import Path

import pytest

from sc2shop.launching import gpu
from sc2shop.rl.reference_policy import PURPOSE, validate_resume, validate_source
from scripts.training.training_control import publish

ROOT = Path(__file__).resolve().parents[2]


def test_every_teacher_and_specialist_recipe_disables_reference_kl():
    for path in (ROOT/'configs/training').glob('*.json'):
        profile = gpu.read(path)
        if profile.get('backend') != 'cuda-jax-ppo':
            continue
        config = profile['config']
        if path.stem == 'student_finetune':
            assert config['reference_kl_purpose'] == PURPOSE
            assert config['reference_kl_coef'] > 0
        else:
            assert config.get('reference_kl_coef', 0) == 0, path.name


def test_accidentally_copied_nonzero_template_is_rejected_before_loading_weights(tmp_path):
    profile = gpu.read(ROOT/'configs/training/ppo.json')
    profile['config']['reference_kl_coef'] = .3
    gpu.write(tmp_path/'profile.json', profile)
    with pytest.raises(ValueError, match='all other training must set reference_kl_coef=0'):
        gpu.prepare_train(tmp_path, {'profile': 'profile.json'}, {})


def test_declaring_mixed_finetuning_does_not_turn_a_teacher_into_a_distilled_source():
    profile = dict(reference_kl_coef=.3, reference_kl_purpose=PURPOSE)
    with pytest.raises(ValueError, match='four router_scales'):
        validate_source(profile, {'model': {}, 'architecture': {}})
    validate_source(profile, {'router_scales': [1., .9, .8, .7]})
    with pytest.raises(ValueError, match='only for explicit'):
        validate_source(dict(profile, hero='斯旺'), {'router_scales': [1., .9, .8, .7]})


def setup_run(tmp_path, purpose=None):
    run = tmp_path/'run'; run.mkdir()
    runtime = tmp_path/'runtime'; (runtime/'configs/training').mkdir(parents=True)
    profile = dict(reference_kl_coef=.3)
    if purpose:
        profile['reference_kl_purpose'] = purpose
    gpu.write(runtime/'configs/training/launch-gpu-rl.json', dict(environment=profile))
    gpu.write(run/'launch.json', dict(runtime=str(runtime)))
    gpu.write(run/'training_control_status.json', dict(supported=['reference_kl_coef']))
    return run, profile


def test_hot_publisher_cannot_reenable_teacher_anchor_but_can_disable_legacy_baseline(tmp_path):
    run, profile = setup_run(tmp_path)
    with pytest.raises(ValueError, match='only for explicit'):
        publish(run, {'reference_kl_coef': .3})
    assert not (run/'training_control.json').exists()
    with pytest.raises(ValueError, match='only for explicit'):
        validate_resume(run, profile)
    plan = publish(run, {'reference_kl_coef': 0.})
    assert plan['revision'] == 1
    validate_resume(run, profile)
    assert gpu.read(run/'training_control_editions/1.json')['plan'] == plan


def test_mixed_finetuning_can_keep_and_hot_adjust_its_authorized_anchor(tmp_path):
    run, profile = setup_run(tmp_path, PURPOSE)
    validate_resume(run, profile)
    plan = publish(run, {'reference_kl_coef': .2})
    assert plan['parameters']['reference_kl_coef'] == .2
    validate_resume(run, profile)
