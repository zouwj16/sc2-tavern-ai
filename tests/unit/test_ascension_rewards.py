"""Direct Ascension and its existing indirect effects must remain additive."""
from unittest.mock import patch
import pytest
from tests.unit.test_hot_buff_coefficients import env_with
from sc2shop.native.scoring import scoring_scope
from sc2shop.native.ascension import bonus
from sc2shop.native.poison import bonus as poison
from sc2shop.native.sunshine import bonus as sunshine
from sc2shop.native.range_buffs import added_range


@pytest.mark.parametrize('dark', [-1,0,1,7,8,16])
@pytest.mark.parametrize('kind,damage,ranged', [('Marine',True,True),('Zealot',True,False),('Medivac',False,False)])
def test_direct_damage_combined_vitals_and_range(dark,kind,damage,ranged):
    env,card=env_with([kind],[]);base=env.power();card.custom2=dark
    d=min(max(dark,0),8)
    assert env.power()==pytest.approx(base*(1+.01*d*(1+damage)+(.1 if d==8 and ranged else 0)))
    assert added_range(env,card,kind,{})==(1. if d==8 and ranged else 0.)


@pytest.mark.parametrize('upgrades', [[31],[28],[28,31],[4,28,31],[27,28,31]])
def test_indirect_effects_are_not_multiplied_again(upgrades):
    env,card=env_with(['Marine']*10,upgrades);card.custom2=8
    with scoring_scope(env) as context:
        stats=context.card(card);direct=bonus(stats);p=poison(stats);s=sunshine(stats)
        concentration=stats.concentration_multiplier
    with patch('sc2shop.native.ascension.bonus',return_value=0.):old=env.power()
    assert env.power()==pytest.approx(old+direct*concentration)
    assert direct==pytest.approx(130)
    with scoring_scope(env) as context:
        assert poison(context.card(card))==p
        assert sunshine(context.card(card))==s


def test_mixed_dynamic_health_sacrifice_and_phantom():
    from sc2shop.native.state import Unit
    env,card=env_with(['Marine','KerriganGhostLab','Medivac'],[])
    card.custom2=8;card.units.append(Unit('Marine',True))
    env.state.positions['gv_献祭生命值'][1]=12000
    with scoring_scope(env) as context:
        stats=context.card(card)
        from sc2shop.native.kerrigan_power import unit_power
        hp=env.rules.economy['units']['KerriganGhostLab']['life_max']+12000
        queen=unit_power(env,'KerriganGhostLab',hp,unit_values=stats.unit_values,card=card)
        assert bonus(stats)==pytest.approx(.26*(stats.unit_values['Marine']+queen)+.08*stats.unit_values['Medivac'])
    env,card=env_with(['Marine'],[]);card.custom2=8
    with scoring_scope(env) as context:assert bonus(context.card(card),100)==pytest.approx(39)
