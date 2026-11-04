import json
from pathlib import Path

from sc2shop.distillation.environment import load_environment
from sc2shop.native.live_rules import effective, normalize
from sc2shop.native.rules import load_rules
from sc2shop.native.pool import CardPool
from sc2shop.rl.backends import make_environment
from sc2shop.rl.evaluation_pool import formal_pool
from sc2shop.rl.config import env_config

ROOT = Path(__file__).resolve().parents[2]
ENVIRONMENT = 'configs/training/distill_environment.json'


def test_distillation_and_new_training_share_effective_reward_and_pool_defaults():
    profile = json.loads((ROOT/'configs/training/ppo.json').read_text('utf8'))
    document, _ = effective(normalize(profile['initial_live_rules'], load_rules()), 0, load_rules())
    training = make_environment(env_config(dict(profile['config'], live_rules_effective=document)))
    config = load_environment(ROOT, ENVIRONMENT)
    distillation = make_environment(env_config(config))
    assert distillation.race_power_coefficients == training.race_power_coefficients == (1.,)*6
    assert distillation.power_unit_values == training.power_unit_values
    assert distillation.public_unit_values == training.public_unit_values
    assert distillation.round_score_weights == training.round_score_weights
    assert distillation.live_reward_parameters == training.live_reward_parameters
    assert distillation.live_buff_coefficients == training.live_buff_coefficients
    assert distillation.pool_copies == training.pool_copies
    assert distillation.power_unit_values['LurkerMP'] == 500
    assert distillation.live_reward_parameters['kerrigan_health_soft_cap'] == 20000
    assert 48 not in distillation.pool_copies and 51 not in distillation.pool_copies  # formal pool by default
    evaluation = make_environment(env_config(formal_pool(config)))
    pool = CardPool(load_rules(), range(1, 13), pool_copies=evaluation.pool_copies)
    assert pool.remaining[48] == 15 and pool.remaining[51] == 13


def test_profile_changes_flow_through_and_explicit_experiments_remain_flexible(tmp_path):
    profile = json.loads((ROOT/'configs/training/ppo.json').read_text('utf8'))
    profile['config']['round_score_weights'][0] = .75
    profile['initial_live_rules']['permanent']['unit_values']['LurkerMP'] = 777
    (tmp_path/'profile.json').write_text(json.dumps(profile), 'utf8')
    (tmp_path/'environment.json').write_text(json.dumps(dict(profile='profile.json',
        overrides=dict(scale=20000, race_power_coefficients=dict(zerg=.8)))), 'utf8')
    config = load_environment(tmp_path, 'environment.json')
    assert config['round_score_weights'][0] == .75
    assert config['live_rules_effective']['reward_values']['LurkerMP'] == 777
    assert config['scale'] == 20000 and config['race_power_coefficients']['zerg'] == .8


def test_explicit_flat_environment_is_kept_as_given(tmp_path):
    config = dict(scale=12345, race_power_coefficients=dict(zerg=.7))
    (tmp_path/'environment.json').write_text(json.dumps(config), 'utf8')
    assert load_environment(tmp_path, 'environment.json') == config
