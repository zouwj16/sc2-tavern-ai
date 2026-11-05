import copy

import pytest

from sc2shop.rl.evaluation_metrics import evaluation_result
from sc2shop.rl.dashboard_history import compact_evaluation,compact_metric


def episode():
    rounds={r:100.*r for r in range(1,17)}
    return dict(seed=1,hero='A',packs=[1],objective=100.,rounds=rounds,base_rounds=rounds,
        round_tavern_levels={r:4 for r in rounds},late_objective=100.,base_late_objective=90.,
        base_early_objective=50.,round10_tavern_level=4,entry_bonus=0.,tavern_bonus=.5,
        freeze_commitments=dict(created=0,fulfilled=0,unavailable=0),
        power_metrics_protocol='raw-and-final-neutral-v1',
        final_card_power=dict(protocol='final-card-name-shares-v2',total=1500.,powers={'甲':1500.}))


def test_complete_publication_contains_both_curves_rankings_and_all_reward_metrics():
    result=evaluation_result([episode()],strict=True,suite='full',update=1,future_metric={'actual':17})
    assert result['publication']['complete']
    assert len(result['base_rounds'])==len(result['round_power_statistics'])==16
    assert result['hero_power_statistics']['A']['mean']==1500.
    assert result['card_power_statistics']['shares']=={'甲':1.}
    assert result['tavern_bonus_statistics']['mean']==.5
    assert compact_evaluation(result)['future_metric']=={'actual':17}
    assert compact_metric(dict(update=1,future_metric={'actual':17}))['future_metric']=={'actual':17}


@pytest.mark.parametrize('failure',['raw','round','cards','identity'])
def test_missing_publication_data_cannot_silently_publish_as_complete(failure):
    rows=[copy.deepcopy(episode())]
    if failure=='raw':del rows[0]['base_rounds']
    elif failure=='round':del rows[0]['base_rounds'][4]
    elif failure=='cards':rows[0]['final_card_power']=None
    else:rows*=2
    with pytest.raises(ValueError):evaluation_result(rows,strict=True)
