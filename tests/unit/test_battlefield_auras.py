import pytest

from sc2shop.native.state import Card, Unit
from sc2shop.rl.native_environment import NativeTrainingEnv
from sc2shop.rl.power_scoring import battlefield_aura_bonus
from sc2shop.native.scoring import context_for, scoring_scope
from sc2shop.native.combat_units import combat_cards
from sc2shop.native.shield_melee import shield_bonus


@pytest.mark.parametrize('hero', ['干扰者', '王虫'])
def test_temporary_reinforcements_supply_battlefield_auras(hero):
    env = NativeTrainingEnv(hero=hero, power_scoring_v7=True, power_auras_v8=True)
    env.reset(17)
    card = Card.from_template(env.rules.templates[2], 1)
    card.units = [Unit('Marine')]
    card.upgrades = []
    env.state.board = [None, card, *([None] * 6)]

    baseline = env.card_power(card)
    env.state.temporary_units = [Unit('Raynor01'), Unit('HotSLeviathan'),
                                 Unit('ArbiterMP', phantom=True)]
    assert battlefield_aura_bonus(env) == pytest.approx(.16)
    env.state.temporary_units += [Unit('ArbiterMP'), Unit('Raynor01')]
    assert env.card_power(card) == pytest.approx(baseline * 1.31)

    card.units.append(Unit('Raynor01'))
    assert battlefield_aura_bonus(env) == pytest.approx(.31)
    env.state.hero = '雷诺'
    assert battlefield_aura_bonus(env) == pytest.approx(.08)


@pytest.mark.parametrize('hero', ['干扰者', '王虫'])
def test_reinforcement_zeratul_uses_the_same_shield_aura_scope(hero):
    env = NativeTrainingEnv(hero=hero, power_scoring_v7=True, power_auras_v8=True)
    env.reset(17)
    env.state.board = [None] * 8
    env.state.temporary_units = [Unit('ZeratulVoidAiur01'), Unit('ZeratulVoidAiur01', phantom=True)]
    assert context_for(env).zeratul_coverage() == pytest.approx(.5)
    with scoring_scope(env):
        _, reinforcements = next(combat_cards(env))
        assert shield_bonus(env, reinforcements) > 0
    env.state.temporary_units += [Unit('ZeratulVoidAiur01')] * 3
    assert context_for(env).zeratul_coverage() == pytest.approx(1.)
