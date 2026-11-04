import copy
from unittest.mock import patch

import pytest

from sc2shop.native.combat_power import raw_power,final_power
from sc2shop.native.scoring import CardStats,scoring_scope
from sc2shop.native.state import Card,Unit
from sc2shop.native.void_crystal import COEFFICIENTS
from sc2shop.rl.native_environment import NativeTrainingEnv
from tests.rule_data import exact


def setup(units,upgrades=(),v7=True,coefficients=None):
    env=NativeTrainingEnv(observation_encoding='structured-v2',power_scoring_v7=v7,power_auras_v8=v7,race_power_coefficients=coefficients)
    env.reset(17);env.state.board=[None]*8
    card=Card.from_template(env.rules.templates[2],1)
    card.units=[Unit(x) if isinstance(x,str) else x for x in units]
    card.upgrades=list(upgrades);card.rules=();env.state.board[1]=card
    return env,card


@pytest.mark.parametrize('v7',[False,True])
def test_unit_coefficients_and_no_duplicate_ordinary_bonus(v7):
    for kind,coefficient in dict(COEFFICIENTS,Marine=.1).items():
        env,card=setup([kind],v7=v7)
        for hero in ['雷诺','攻城坦克']:
            env.state.hero=hero;card.upgrades=[];base=env.power()
            card.upgrades=[18]
            assert env.power()==pytest.approx(base*(1+coefficient))


def test_mixed_card_is_weighted_by_real_unit_value_including_race_coefficients():
    for coefficient in [1.,.6]:
        env,card=setup(['Tempest2','TempestPurifier','VoidRay','VoidRayShakuras','VoidRayTaldarim','Marine',Unit('TempestPurifier',True)],coefficients={'protoss':coefficient})
        card.upgrades=[];base=env.power();public=final_power(env);values=env.power_unit_values
        card.upgrades=[18]
        assert env.power()-base==pytest.approx(.3*(values['Tempest2']+values['TempestPurifier'])+.1*values['Marine'])
        assert final_power(env)-public==pytest.approx(.3*(500+900)+.1*50)


def test_ineffective_layers_do_not_count_for_concentration_or_phantom_targets():
    for kind in ['VoidRay','VoidRayShakuras','VoidRayTaldarim']:
        env,card=setup([kind,Unit('Tempest2',True)],[17])
        base=env.power();card.upgrades.append(18)
        assert env.power()==base
        with scoring_scope(env) as context:assert context.card(card).concentration_multiplier==1.
        card.units.append(Unit('Tempest2'))
        with scoring_scope(env) as context:assert context.card(card).concentration_multiplier==1.02


def test_stackable_layers_disabled_upgrade_and_legacy_path():
    for v7 in [False,True]:
        for kind,expected in [('Tempest2',1.6*1.02),('VoidRay',1.)]:
            env,card=setup([kind],v7=v7);base=env.power();card.upgrades=[18,18]
            assert env.power()==pytest.approx(base*expected)
            env.attribute_upgrades=frozenset()
            assert env.power()==base


def test_forge_ground_bonus_does_not_inherit_the_air_units_crystal_coefficient():
    for v7 in [False,True]:
        env,card=setup(['Tempest2','Marine'],v7=v7)
        env.state.hero='锻炉';env.state.hero_state['forge_points']=100
        base=env.power();card.upgrades=[18]
        assert env.power()-base==pytest.approx(.3*500+.1*50+.1*25)


def test_no_unit_histogram_when_absent_and_scoring_preserves_state_and_inputs():
    env,card=setup(['Tempest2'])
    with patch.object(CardStats,'unit_counts',property(lambda self: (_ for _ in ()).throw(AssertionError('unused histogram')))):
        env.power()
    card.upgrades=[18]
    state=copy.deepcopy(env.get_state());rng=env.rng.getstate();obs=env.observe();base=raw_power(env)
    env.power();final_power(env)
    assert env.get_state()==state and env.rng.getstate()==rng
    assert exact(obs,env.observe()) and raw_power(env)==base
    assert env.protocol['void_crystal']['unit_coefficients']==COEFFICIENTS
