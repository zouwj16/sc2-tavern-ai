from copy import deepcopy

import pytest

from sc2shop.native.live_rules import empty_plan, normalize, effective, validate_effective
from sc2shop.native.rules import load_rules
from sc2shop.rl.evaluation import evaluation_configuration
from sc2shop.rl.evaluation_pool import formal_pool
from sc2shop.rl.backends import make_environment
from sc2shop.rl.config import DEFAULTS, env_config


def training_config():
    rules=load_rules()
    plan=empty_plan();plan['revision']=1
    plan['permanent']['card_pool_copies']={'48':8,'51':7}
    plan['permanent']['unit_values']={'Spectre':500}
    plan['permanent']['buff_coefficients']={'18':{'units':{'Tempest2':.3}}}
    document,_=effective(normalize(plan,rules),0,rules)
    plugin=dict(version=1,id='pool',name='pool',description='training pool',operations=[
        dict(type='card_pool_copies',card_id=48,card_name=rules.templates[48].name,copies=3)])
    return dict(DEFAULTS,backend='native',observation_encoding='structured-v2',
        packs=list(range(1,13)),banned_cards=[52],interventions=[plugin],
        live_rules_file='live_rules.json',live_rules_effective=document)


def test_formal_pool_actual_environment_and_training_are_independent():
    config=training_config();before=deepcopy(config)
    state=dict(config=config,live_rules=dict(desired=config['live_rules_effective']))
    evaluated=evaluation_configuration(state)
    validate_effective(evaluated['live_rules_effective'],load_rules())
    assert evaluated['live_rules_effective']['reward_values']['Spectre']==500
    assert evaluated['live_rules_effective']['buff_coefficients']==config['live_rules_effective']['buff_coefficients']
    actual=make_environment(env_config(evaluated))
    standard=make_environment(env_config(dict(DEFAULTS,backend='native',observation_encoding='structured-v2',packs=list(range(1,13)))))
    actual.reset(19);standard.reset(19)
    assert actual.pool.remaining==standard.pool.remaining
    assert actual.state.shop==standard.state.shop
    training=make_environment(env_config(config));training.reset(19)
    assert dict(training.pool_copies)=={48:8,51:7}
    assert training.pool.remaining[52]==0
    assert config==before
    assert formal_pool(evaluated)==evaluated


def test_unit_value_defaults_and_formal_evaluation_keep_the_same_values():
    rules=load_rules();profile=formal_pool(training_config())
    for kind,value in dict(DuskWing=500,Battlecruiser=600,Battlecruiser2=600).items():
        assert rules.reward_unit_values[kind]==value
        assert profile['live_rules_effective']['reward_values'][kind]==value
    assert rules.unit_value('DuskWing')==350
    assert rules.unit_value('Battlecruiser')==rules.unit_value('Battlecruiser2')==700

