from pathlib import Path
from unittest.mock import patch

import pytest

from sc2shop.native.state import Card,Unit
from sc2shop.native.shield_melee import ground_only_types,scene
from sc2shop.rl.live_environment import LiveTrainingEnv
from sc2shop.native.live_rules import empty_plan,normalize,effective


def environment(v7=True):
    env=LiveTrainingEnv(hero='雷诺',power_scoring_v7=v7,power_auras_v8=v7)
    env.reset(17);env.state.hero='雷诺';env.state.board=[None]*8
    return env


def card(env,slot,kinds,upgrades=()):
    value=Card.from_template(env.rules.templates[2],slot)
    value.units=[Unit(k) for k in kinds];value.upgrades=list(upgrades);value.rules=()
    env.state.board[slot]=value
    return value


def test_ground_discount_classification_keeps_unrelated_exemptions():
    kinds=ground_only_types()
    assert {'Zealot','Immortal','SiegeTank'}<=kinds
    assert not {'Marine','Stalker','Liberator','LiberatorAG','OpsLiberator','OpsLiberatorAG','SILiberator',
                'SILiberator2','MengskBC','MengskBC2','SJHyperion','Queen','Infestor'}&kinds


VIKINGS = ('VikingFighter','VikingAssault','HelsAngelFighter','HelsAngelAssault',
           'MengskVikingFighter','MengskVikingAssault')


@pytest.mark.parametrize('v7',[True,False])
@pytest.mark.parametrize('kind',VIKINGS)
def test_all_viking_forms_keep_full_power_and_do_not_add_ground_only_value(v7,kind):
    from sc2shop.native.combat_power import final_power,raw_power
    env=environment(v7);army=card(env,1,[kind])
    raw=env.rules.economic_unit_values[kind];value=env.power_unit_values[kind]
    assert kind not in ground_only_types()
    assert scene(env)['ground_only']==0.
    assert scene(env)['total']==raw
    assert scene(env)['coefficient']==1.
    assert env.power()==pytest.approx(value)
    assert final_power(env)==pytest.approx(value)
    assert raw_power(env)==raw
    # In a mixed army only Immortal is penalized; Viking remains in total army value.
    army.units.append(Unit('Immortal'))
    fraction=350/(350+raw)
    assert scene(env)['fraction']==pytest.approx(fraction)
    expected=value+350*(1-.3*fraction)
    assert env.power()==pytest.approx(expected)
    army.units.pop();card(env,2,['Immortal'])
    assert env.power()==pytest.approx(expected)  # same result across cards


def test_phantom_vikings_do_not_dilute_penalty_and_other_ground_units_stay_in_scope():
    from sc2shop.native.shield_melee import metadata
    env=environment();army=card(env,1,['Immortal'])
    army.units.extend(Unit(kind,True) for kind in VIKINGS)
    assert scene(env)['fraction']==1. and env.power()==pytest.approx(350*.7)
    assert {'WarHound','Lurker','LurkerBurrowed','LurkerMP','LurkerMPBurrowed'}<=ground_only_types()
    assert metadata()['VikingAssault']['melee'] is False
    assert metadata()['HelsAngelAssault']['melee'] is False
    assert env.protocol['shield_melee']['ground_only_excluded_units']==sorted({'Queen','Infestor',*VIKINGS})


def test_army_academy_rapid_production_gains_three_undiscounted_vikings():
    from sc2shop.native.production import rapid
    env=environment()
    academy=Card.from_template(env.rules.templates[13],1)
    env.state.board[1]=academy
    before=env.power()
    count=sum(u.type=='VikingAssault' for u in academy.units)
    hounds=sum(u.type=='WarHound' for u in academy.units)
    initial=scene(env)
    rapid(env,1)
    assert sum(u.type=='VikingAssault' for u in academy.units)==count+3
    # Starting WarHounds remain penalized, but no Viking enters the numerator.
    ground,total=initial['ground_only'],initial['total']
    assert ground==300*hounds and scene(env)['ground_only']==ground
    viking=(total-ground)/count  # composition weight of one Viking
    assert scene(env)['total']==pytest.approx(total+3*viking)
    assert before==pytest.approx(ground*(1-.3*ground/total)+count*150)
    assert env.power()==pytest.approx(ground*(1-.3*ground/(total+3*viking))+(count+3)*150)


@pytest.mark.parametrize('v7',[True,False])
def test_fifty_percent_ground_gravity_card_scope_and_hot_fixed_coefficient(v7):
    env=environment(v7)
    army=card(env,1,['Immortal']+['Marine']*7)
    before=env.power()
    assert scene(env)['fraction']==.5 and scene(env)['coefficient']==.85
    assert before==pytest.approx(700*.925)
    army.upgrades=[34]
    assert scene(env)['gravity']==1.
    assert env.power()==pytest.approx(700*1.05)
    assert env.power()/before-1==pytest.approx(5/37)
    env.state.board=[None]*8
    card(env,1,['Immortal']);card(env,2,['Marine']*7,[34])
    assert env.power()==pytest.approx(350+350*1.05)
    assert env.power()/before-1==pytest.approx(4/37)
    plan=empty_plan();plan['revision']=1;plan['permanent']['buff_coefficients']={'34':{'default':.08}}
    desired,_=effective(normalize(plan,env.rules),0,env.rules)
    env._activate(env._compile(desired))
    assert env.power()==pytest.approx(350+350*1.08)


def test_partial_gravity_support():
    env=environment()
    card(env,1,['Immortal']);card(env,2,['Marine']*6);card(env,3,['Marine'],[34])
    assert scene(env)['gravity']==pytest.approx(50/(.3*700))
    expected=350*(.85+.15*50/(.3*700))+300+50*1.05
    assert env.power()==pytest.approx(expected)


@pytest.mark.parametrize('kind,anti_air', [
    ('Battlecruiser', True), ('Battlecruiser2', True),
])
def test_low_anti_air_units_are_discounted_and_can_supply_gravity(kind, anti_air):
    from sc2shop.native.combat_power import final_power
    env=environment()
    army=card(env,1,[kind])
    base=env.rules.economic_unit_values[kind]
    assert scene(env)['ground_only']==base
    assert scene(env)['support']==0
    assert env.power()==pytest.approx(env.power_unit_values[kind]*.7)
    assert final_power(env)==pytest.approx(env.public_unit_values[kind]*.7)

    army.upgrades=[34]
    result=scene(env)
    assert result['support']==(base if anti_air else 0)
    assert result['gravity']==float(anti_air)
    multiplier=1.05 if anti_air else .7*1.05
    with patch.object(Path,'read_bytes',side_effect=AssertionError('No scoring file reads')):
        assert env.power()==pytest.approx(env.power_unit_values[kind]*multiplier)
        assert final_power(env)==pytest.approx(env.public_unit_values[kind]*multiplier)


@pytest.mark.parametrize('v7',[True,False])
@pytest.mark.parametrize('kind,anti_air',[('Liberator',True),('LiberatorAG',False)])
def test_liberators_keep_full_power_and_original_gravity_eligibility(v7,kind,anti_air):
    from sc2shop.native.combat_power import final_power
    env=environment(v7);army=card(env,1,[kind])
    raw=env.rules.economic_unit_values[kind];value=env.power_unit_values[kind]
    assert scene(env)['ground_only']==0.
    assert env.power()==pytest.approx(value)
    assert final_power(env)==pytest.approx(value)
    card(env,2,['Immortal'])
    expected=value+350*(1-.3*350/(raw+350))
    assert env.power()==pytest.approx(expected)
    env.state.board[2]=None;army.upgrades=[34]
    assert scene(env)['support']==(raw if anti_air else 0.)
    assert env.power()==pytest.approx(value*1.05)
    assert final_power(env)==pytest.approx(value*1.05)


def test_time_scale_hero_and_upgrade_both_use_fifteen_percent():
    env=environment();army=card(env,1,['Marine'])
    env.state.hero='狂热者'
    assert env.power()==pytest.approx(50*1.15)
    assert env.protocol['hero_reward_protocol']['zealot_power_bonus']==.15
    env.state.hero='雷诺';army.upgrades=[16]
    assert env.power()==pytest.approx(50*1.15)


@pytest.mark.parametrize('support_count,expected_relief',[(2,1/3),(4,2/3),(6,1.)])
def test_relaxed_gravity_threshold_cross_card(support_count,expected_relief):
    env=environment()
    # Total neutral base value 1000; 100/200/300 in gravity anti-air support.
    card(env,1,['Immortal']*2)
    card(env,2,['Marine']*support_count,[34])
    card(env,3,['Marine']*(6-support_count))
    result=scene(env)
    assert result['gravity']==pytest.approx(expected_relief)
    assert result['coefficient']==pytest.approx(1-.3*.7*(1-expected_relief))


def test_ground_only_maximum_penalty_is_thirty_percent():
    env=environment()
    card(env,1,['LurkerMP'])
    assert scene(env)['coefficient']==.7
    assert env.power()==pytest.approx(env.power_unit_values['LurkerMP']*.7)


def test_support_units_are_not_penalized_and_have_requested_reward_values():
    env=environment()
    card(env,1,['Queen','Infestor','Viper'])
    assert scene(env)['ground_only']==0.
    assert env.power()==pytest.approx(env.rules.reward_unit_values['Queen']+2000)
    assert env.rules.unit_value('Infestor')==250
    assert env.rules.unit_value('Viper')==400
    assert env.rules.unit_value('Queen')==175 and env.rules.reward_unit_values['Queen']==100
    assert env.protocol['unit_reward_values']==dict(Queen=100,Infestor=1000,Viper=1000,
                                                  DuskWing=500,Battlecruiser=600,Battlecruiser2=600)
