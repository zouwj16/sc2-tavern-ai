import pytest

from tests.unit.test_hot_buff_coefficients import env_with,activate
from sc2shop.native.live_rules import empty_plan
from sc2shop.native.scoring import scoring_scope
from sc2shop.native.combat_power import final_power
from sc2shop.native.state import Unit


@pytest.mark.parametrize('race,coefficient',[(0,.06),(1,.15),(2,.08),(3,.1)])
def test_poison_uses_card_race_even_with_foreign_units(race,coefficient):
    env,card=env_with(['Tempest2'],[31])
    identity=next(k for k,t in env.rules.templates.items() if t.race==race)
    card.template_id=identity;card.race=race
    assert env.power()==pytest.approx(500*(1+coefficient))


def test_poison_race_hot_override_is_public_and_keeps_reflect_synergy():
    env,card=env_with(['Tempest2'],[4,31])
    identity=next(k for k,t in env.rules.templates.items() if t.race==2)
    card.template_id=identity;card.race=2
    plan=empty_plan();plan['revision']=1
    plan['permanent']['buff_coefficients']={'31':{'races':{'protoss':.07}}}
    activate(env,plan)
    assert env.power()==pytest.approx(500*(1+.2+.07+.1)*1.02)
    assert final_power(env)==env.power()


@pytest.mark.parametrize('kind',['Tempest2','Tempest','TempestPurifier'])
def test_electromagnetic_tempest_variants(kind):
    env,card=env_with([kind],[32])
    assert env.power()==pytest.approx(env.power_unit_values[kind]*1.15)


def test_airdrop_boundary_and_range_upgrade_change_the_real_score():
    env,card=env_with(['Marine'],[2])
    assert env.power()==pytest.approx(50*1.1)  # range 5 is short
    card.upgrades=[2,11]
    assert env.power()==pytest.approx(50*(1+.15-.1))  # negative airdrop does not add concentration
    card.units.append(Unit('Tempest2'))
    card.upgrades=[2]
    assert env.power()==pytest.approx(50*1.1+500*.9)


def test_airdrop_hot_negative_and_parameter_restore():
    env,card=env_with(['Tempest2'],[2])
    plan=empty_plan();plan['revision']=1
    plan['permanent']['reward_parameters']={'nova_airdrop_long_coefficient':-.2}
    activate(env,plan)
    assert env.power()==pytest.approx(500*.8)
    replay=env.replay_state();env.restore_replay(replay)
    assert env.power()==pytest.approx(500*.8)


def test_airdrop_kerrigan_dynamic_value_uses_the_same_unit_coefficient():
    env,card=env_with(['KerriganChar'],[])
    before=env.power()
    card.upgrades=[2]
    assert env.power()==pytest.approx(before*.9)


@pytest.mark.parametrize('hero,hero_multiplier',[('蟑螂',1.2),('狂热者',1.15)])
@pytest.mark.parametrize('race,poison',[(0,.06),(1,.15)])
def test_poison_coefficient_also_scales_hero_bonuses(hero,hero_multiplier,race,poison):
    env,card=env_with(['Tempest2'],[31])
    env.state.hero=hero
    identity=next(k for k,t in env.rules.templates.items() if t.race==race)
    card.template_id=identity;card.race=race
    assert env.power()==pytest.approx(500*(1+poison)*hero_multiplier)
