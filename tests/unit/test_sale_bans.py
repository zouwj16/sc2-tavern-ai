from types import SimpleNamespace

import pytest

from sc2shop.native.live_rules import empty_plan, normalize, effective, validate_effective


@pytest.fixture
def rules():
    return SimpleNamespace(templates={76:object(),42:object()},reward_unit_values={})


def test_sale_ban_roundtrip_and_clear(rules):
    plan=empty_plan();plan['permanent']['banned_card_sales']=[76,42]
    normalized=normalize(plan,rules)
    assert normalized['permanent']['banned_card_sales']==[42,76]
    doc,_=effective(normalized,5,rules)
    assert validate_effective(doc,rules)['banned_card_sales']==[42,76]
    normalized['permanent']['banned_card_sales']=[]
    cleared,_=effective(normalize(normalized,rules),6,rules)
    assert cleared['banned_card_sales']==[]
    old,_=effective(normalize(empty_plan(),rules),0,rules)
    assert 'banned_card_sales' not in old


@pytest.mark.parametrize('value',[[True],[76.0],['76'],[0],[-1],[999],[76,76],{},None])
def test_sale_bans_reject_invalid_ids(rules,value):
    plan=empty_plan();plan['permanent']['banned_card_sales']=value
    with pytest.raises(ValueError):normalize(plan,rules)


def test_sale_bans_are_not_temporary_numeric_layers(rules):
    plan=empty_plan()
    plan['temporary']=[dict(id='ban',start_update=0,end_update=10,banned_card_sales=[76])]
    with pytest.raises(ValueError):normalize(plan,rules)


def test_formal_scoring_removes_training_sale_bans(rules):
    from sc2shop.rl.evaluation_scoring import permanent_scoring
    plan=empty_plan();plan['permanent']['banned_card_sales']=[76]
    doc,_=effective(normalize(plan,rules),0,rules)
    result=permanent_scoring(dict(live_rules_effective=doc))
    assert 'banned_card_sales' not in result['live_rules_effective']
    assert doc['banned_card_sales']==[76]
