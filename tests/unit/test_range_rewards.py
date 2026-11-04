"""Numeric reward contracts, independent of the compiled implementation tables."""
import copy
from pathlib import Path
from unittest.mock import patch

import pytest

from sc2shop.native.combat_power import final_power
from sc2shop.native.conditional_buffs import effective_range
from sc2shop.native.live_rules import empty_plan
from sc2shop.native.scoring import scoring_scope, undiscounted_card_power
from sc2shop.native.state import Unit
from tests.unit.test_hot_buff_coefficients import activate, env_with


EXPECTED = {
    'Marine': {5:.2, 7:.25, 11:.15, 22:.15, 36:.15, 40:.175},
    'Zealot': {5:.2, 7:.2, 11:.05, 22:0., 36:.05, 40:.125},
    'HellionTank2': {5:.2, 7:.2, 11:.05, 22:0., 36:.05, 40:.125},
    'SiegeTank': {5:.2, 7:.25, 11:.15, 22:0., 36:.15, 40:.175},
    'Medivac': {5:0., 7:.1, 11:0., 22:0., 36:.05, 40:0.},
    'Tempest2': {5:.2, 7:.25, 11:.15, 22:0., 36:.15, 40:.175},
    **{kind:{5:.2, 7:.25, 11:.15, 22:.15, 36:.15, 40:.175}
       for kind in ('Lurker','LurkerBurrowed','LurkerMP','LurkerMPBurrowed')},
}


@pytest.mark.parametrize('v7', [False,True])
@pytest.mark.parametrize('kind,upgrades', EXPECTED.items())
def test_each_compound_upgrade_uses_only_effective_unit_parts(v7,kind,upgrades):
    env,card=env_with([kind],[]);env.power_scoring_v7=v7
    baseline=env.power()
    for upgrade,coefficient in upgrades.items():
        card.upgrades=[upgrade]
        assert env.power()==pytest.approx(baseline*(1+coefficient)),(v7,kind,upgrade)
        assert final_power(env)==pytest.approx(env.power())


@pytest.mark.parametrize('v7', [False,True])
def test_mixed_card_phantoms_and_compound_parts_are_not_duplicated(v7):
    env,card=env_with(['Marine','Zealot','SiegeTank','Medivac','Lurker'],[7,11,22,36,40])
    env.power_scoring_v7=v7
    card.units.append(Unit('Lurker',True))
    with scoring_scope(env) as context:
        expected=sum(context.unit_values[k]*(1+sum(EXPECTED[k][u] for u in card.upgrades))
                     for k in ('Marine','Zealot','SiegeTank','Medivac','Lurker'))
        assert undiscounted_card_power(env,card)==pytest.approx(expected)
        # Five effective attached buffs multiply once at the outer card boundary.
        assert env.card_power(card)==pytest.approx(expected*1.16)


@pytest.mark.parametrize('kind', ['Marine','Lurker','LurkerBurrowed','LurkerMP','LurkerMPBurrowed'])
def test_tank_spines_remove_damage_penalty_without_a_second_range_reward(kind):
    env,card=env_with([kind],[]);env.state.hero='攻城坦克';baseline=env.power()
    card.upgrades=[22]
    assert env.power()==pytest.approx(baseline*1.2)
    card.upgrades=[7,11,22,36,40]
    with scoring_scope(env):
        assert undiscounted_card_power(env,card)==pytest.approx(baseline*2.225)
    with scoring_scope(env) as context:
        assert effective_range(context.card(card),kind)>0


def test_disabled_and_nonstacking_upgrades_and_support_units():
    env,card=env_with(['Marine'],[7,7])
    assert env.power()==pytest.approx(50*1.25)
    env.attribute_upgrades=frozenset(env.attribute_upgrades-{7})
    assert env.power()==pytest.approx(50)
    card.upgrades=[22,11,40];card.units=[Unit('Medivac')]
    with scoring_scope(env) as context:
        assert context.card(card).concentration_multiplier==1.


def test_hot_coefficients_keep_scope_and_temporary_public_separation():
    env,card=env_with(['Marine','Zealot','SiegeTank'],[22])
    before=env.power();plan=empty_plan();plan['revision']=1
    plan['temporary']=[dict(id='spines',start_update=0,end_update=10,
        buff_coefficients={'22':{'default':.3,'units':{'SiegeTank':.9,'Zealot':.9}}})]
    activate(env,plan)
    # Only the biological ranged Marine receives the scaled reward.
    assert env.power()==pytest.approx(before+50*.15)
    assert final_power(env)==pytest.approx(before)


def test_scoring_is_read_only_and_static_tables_are_reused_without_io():
    env,card=env_with(['Marine','Lurker','Zealot'],[7,11,22,36,40])
    expected=env.power();before=copy.deepcopy(env.replay_state())
    tables=env.rules.unit_filters.range_buff_tables
    with patch.object(Path,'read_bytes',side_effect=AssertionError('score read a file')):
        for _ in range(10):assert env.power()==pytest.approx(expected)
    assert env.rules.unit_filters.range_buff_tables is tables
    from tests.rule_data import exact
    assert exact(before,env.replay_state())


def test_combined_cache_reuses_coefficients_but_not_card_power_or_dynamic_health():
    from sc2shop.native.state import Card
    env,first=env_with(['Marine'],[11,36,40])
    queen=Card.from_template(env.rules.templates[76],2)
    queen.units=[Unit('KerriganGhostLab')];queen.upgrades=[11,36,40];queen.rules=()
    env.state.board[2]=queen
    env.state.positions['gv_献祭生命值'][2]=12000
    with scoring_scope(env) as context:
        a=context.card(first).base();b=context.card(queen).base()
        assert undiscounted_card_power(env,first)==pytest.approx(a*1.475)
        assert undiscounted_card_power(env,queen)==pytest.approx(b*1.475)
        assert len(context.range_coefficients)==1
    env.state.positions['gv_献祭生命值'][2]=20000
    with scoring_scope(env) as context:
        assert context.range_coefficients=={}
        value=context.card(queen).base()
        assert value>b
        assert undiscounted_card_power(env,queen)==pytest.approx(value*1.475)


def test_conditional_range_uses_same_lurker_spines_and_tactical_increments():
    env,card=env_with(['Lurker'],[])
    with scoring_scope(env) as context:baseline=effective_range(context.card(card),'Lurker')
    card.upgrades=[7,11,22,36,40]
    with scoring_scope(env) as context:
        assert effective_range(context.card(card),'Lurker')==pytest.approx(baseline+7.)
