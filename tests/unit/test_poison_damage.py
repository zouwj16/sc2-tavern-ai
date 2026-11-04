import copy

import pytest

from tests.unit.test_hot_buff_coefficients import env_with, activate
from sc2shop.native.combat_power import final_power
from sc2shop.native.live_rules import empty_plan
from sc2shop.native.poison import bonus
from sc2shop.native.scoring import scoring_scope
from sc2shop.native.state import Unit


def set_race(env, card, race):
    card.template_id = next(k for k, t in env.rules.templates.items() if t.race == race)
    card.race = race


def poison(env, card):
    with scoring_scope(env) as context:
        return bonus(context.card(card))


@pytest.mark.parametrize('v7', [False, True])
@pytest.mark.parametrize('race,coefficient', [(0, .06), (1, .15), (2, .08), (3, .1)])
def test_fifty_percent_damage_scales_the_entire_poison_coefficient(v7, race, coefficient):
    env, card = env_with(['Tempest2'], [27, 31])
    env.power_scoring_v7 = v7
    set_race(env, card, race)
    # The old base formula values unpaired Potential at .1; v7 gives it no
    # standalone reward. Neither baseline is added again by the poison term.
    ordinary = 0. if v7 else .1
    assert env.power() == pytest.approx(500 * (1 + ordinary + coefficient * 1.5) * 1.02)
    assert poison(env, card) == pytest.approx(500 * coefficient * 1.5)


@pytest.mark.parametrize('upgrade,damage', [(12, .4), (17, .25), (21, .3), (27, .5), (33, .2), (40, .25)])
def test_damage_uses_physical_increase_instead_of_half_weight_reward(upgrade, damage):
    env, card = env_with(['Tempest2'], [upgrade, 31])
    set_race(env, card, 0)
    assert poison(env, card) == pytest.approx(30 * (1 + damage))


@pytest.mark.parametrize('upgrades', [[10], [11], [14], [16], [18], [32], [36], [13, 30, 39]])
def test_speed_range_and_life_do_not_multiply_poison(upgrades):
    env, card = env_with(['Tempest2'], upgrades + [31])
    set_race(env, card, 0)
    assert poison(env, card) == pytest.approx(30)


def test_damage_adds_and_nonstacking_poison_and_frenzy_count_once():
    env, card = env_with(['Tempest2'], [17, 17, 21, 21, 31, 31])
    set_race(env, card, 0)
    assert poison(env, card) == pytest.approx(30 * 1.8)
    card.upgrades = [17, 17, 31]
    assert env.power() == pytest.approx(500 * (1 + .25 + .09) * 1.04)
    card.upgrades.append(31)
    assert env.power() == pytest.approx(500 * (1 + .25 + .09) * 1.04)


@pytest.mark.parametrize('hero', ['雷诺', '攻城坦克'])
def test_mixed_units_only_receive_their_applicable_tactical_and_spine_damage(hero):
    env, card = env_with(['Marine', 'Zealot', 'Tempest2'], [7, 22, 31])
    env.state.hero = hero
    set_race(env, card, 0)
    with scoring_scope(env) as context:
        stats = context.card(card)
        expected = .06 * (stats.unit_values['Marine'] * (1. if hero == '攻城坦克' else .9)
                         + stats.unit_values['Zealot'] * 1.2 + 500)
        assert bonus(stats) == pytest.approx(expected)


def test_forge_damage_is_added_once_and_lifting_removes_its_ground_effect():
    env, card = env_with(['Marine'], [27, 31])
    env.state.hero = '锻炉'
    env.state.hero_state['forge_points'] = 100
    set_race(env, card, 0)
    assert poison(env, card) == pytest.approx(50 * .06 * 2.)
    card.upgrades = [27]
    baseline = env.power()
    card.upgrades.append(31)
    assert env.power() == pytest.approx((baseline + 6) * 1.02)
    card.upgrades.append(5)
    assert poison(env, card) == pytest.approx(50 * .06 * 1.5)


def test_golden_promotion_and_void_energy_use_live_card_state():
    env, card = env_with(['Tempest2'], [6, 31])
    set_race(env, card, 0)
    assert poison(env, card) == pytest.approx(30 * 1.1)
    card.gold = True
    assert poison(env, card) == pytest.approx(30 * 1.2)
    card.upgrades = [31, 37]
    card.custom2 = 3
    card.custom6 = 2
    card.unit_type3 = True
    assert poison(env, card) == pytest.approx(30 * (1 + .06 + .25))
    card.custom6 = 4
    assert poison(env, card) == pytest.approx(30 * (1 + .06 + .45))


def test_hot_poison_overrides_are_scaled_but_damage_reward_overrides_are_not_physics():
    env, card = env_with(['Marine', 'Tempest2'], [17, 31])
    set_race(env, card, 0)
    plan = empty_plan()
    plan['revision'] = 1
    plan['permanent']['buff_coefficients'] = {'17': {'default': 1.},
        '31': {'default': .2, 'units': {'Marine': .3}}}
    plan['temporary'] = [dict(id='poison-explore', start_update=0, end_update=10,
        buff_coefficients={'31': {'default': .4}})]
    activate(env, plan)
    assert poison(env, card) == pytest.approx((50 * .3 + 500 * .4) * 1.25)
    with scoring_scope(env, unit_values=env.public_unit_values) as context:
        assert bonus(context.card(card)) == pytest.approx((50 * .3 + 500 * .2) * 1.25)
    assert env.power() > final_power(env)
    env.attribute_upgrades = env.attribute_upgrades - {31}
    assert poison(env, card) == 0.


def test_disabling_damage_reward_does_not_remove_its_physical_effect():
    env, card = env_with(['Tempest2'], [17, 31])
    set_race(env, card, 0)
    env.attribute_upgrades = env.attribute_upgrades - {17}
    assert env.power() == pytest.approx(500 * (1 + .075))


def test_battery_keeps_its_existing_durability_estimate_on_poison():
    env, card = env_with(['Tempest2'], [31])
    env.state.hero = '护盾电池'
    set_race(env, card, 0)
    assert env.power() == pytest.approx(500 * 1.06 * 1.2)


def test_dynamic_kerrigan_value_and_phantom_units_use_existing_weighting():
    env, card = env_with(['KerriganChar', 'Marine'], [27, 31])
    set_race(env, card, 0)
    env.state.positions['gv_献祭生命值'][1] = 10000
    card.units.append(Unit('Tempest2', phantom=True))
    with scoring_scope(env) as context:
        stats = context.card(card)
        assert bonus(stats) == pytest.approx(.09 * stats.base())
    plan = empty_plan()
    plan['revision'] = 1
    plan['permanent']['buff_coefficients'] = {'31': {'units': {'KerriganChar': .2}}}
    activate(env, plan)
    with scoring_scope(env) as context:
        stats = context.card(card)
        assert bonus(stats) == pytest.approx(1.5 * ((stats.base() - 50) * .2 + 50 * .06))


def test_reward_read_does_not_mutate_game_or_observation_and_restores_exactly():
    env, card = env_with(['Marine', 'Tempest2'], [27, 31])
    before = copy.deepcopy(env.replay_state())
    observation = copy.deepcopy(env.observe())
    score = env.power()
    assert env.replay_state() == before
    from tests.rule_data import exact
    assert exact(env.observe(), observation)
    env.restore_replay(before)
    assert env.power() == score
    assert env.protocol['poison']['version'] == 'poison-damage-scaled-v1'
