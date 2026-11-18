import pytest

from sc2shop.native.state import Card, Unit
from sc2shop.rl.native_environment import NativeTrainingEnv
from sc2shop.rl.power_scoring import battlefield_aura_bonus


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
