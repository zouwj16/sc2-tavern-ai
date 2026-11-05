from copy import deepcopy
import json
from unittest.mock import patch

import pytest

from sc2shop.rl.evaluation_scope import initialize, project, read, configure, cache_result
from sc2shop.rl.evaluation_sampling import draw, prepare_job, protocol
from sc2shop.rl.evaluation import validate_cases
from sc2shop.rl.evaluation_metrics import evaluation_result
from tests.unit.test_dashboard_history import run, write


SCOPE = dict(version=1, heroes=['米拉'])


def sample():
    rows=[]
    for hero, value, share, card in [('米拉',10,[1,0,0,0],'mira'),('巨像',1000,[0,1,0,0],'other')]:
        for i in range(8):
            rows.append(dict(hero=hero,seed=len(rows)+1,packs=[1],objective=value+i,
                rounds={str(r):value+r+i for r in range(1,17)},
                base_rounds={str(r):value+r+i-1 for r in range(1,17)},
                round_tavern_levels={str(r):3 for r in range(1,17)},late_objective=value+i,
                base_late_objective=value+i-1,base_early_objective=value+i-1,round10_tavern_level=3,
                final_card_power=dict(powers={card:value}),card_race_shares=share,unit_race_shares=share,
                power_metrics_protocol='raw-and-final-neutral-v1',entry_bonus=0,tavern_bonus=0,
                freeze_commitments=dict(created=0,fulfilled=0,unavailable=0)))
    return evaluation_result(rows,strict=True,update=2,steps=32,suite='full',suite_id='all',
                             card_pool='formal',policy='argmax')


def test_projection_recomputes_all_metrics_and_keeps_original_episodes():
    original=sample();before=deepcopy(original)
    actual=project(original,SCOPE)
    expected=evaluation_result(original['episodes'][:8],strict=True)
    for key in ('statistics','rounds','early_statistics','late_statistics','base_rounds',
                'base_late_statistics','base_early_statistics','round10_tavern_statistics',
                'card_power_statistics','hero_race_statistics','hero_objective_statistics','hero_power_statistics'):
        assert actual[key]==expected[key]
    assert actual['scope_source']['episodes']==16
    assert actual['statistics']['n']==8
    assert actual['card_power_statistics']['shares']=={'mira':1}
    assert original==before
    assert project(original,None) is original
    with pytest.raises(ValueError,match='original evaluation episodes'):
        project(dict(status='complete'),SCOPE)


def test_new_specialist_scopes_are_pinned_but_partial_bias_stays_all_hero(tmp_path):
    assert initialize(tmp_path,dict(hero=''),dict(permanent=dict(hero_probabilities={'米拉':.5}))) is None
    assert initialize(tmp_path,dict(hero=''),dict(permanent=dict(hero_probabilities={'米拉':1})))==SCOPE
    assert read(tmp_path)==SCOPE
    with pytest.raises(ValueError,match='differs'):
        initialize(tmp_path,dict(hero='巨像'))


def test_dashboard_existing_cache_rebuilds_all_points_and_rankings_on_scope_change(tmp_path):
    from sc2shop.rl.dashboard_history import HistoryStore
    path=run(tmp_path,'trial',[1,2])
    original=sample()
    (path/'evaluations.jsonl').write_text(json.dumps(original)+'\n',encoding='utf8')
    write(path/'eval_results/full.json',original)
    store=HistoryStore(tmp_path)
    assert store.compare(['trial'])['trajectories'][0]['evaluations'][0]['statistics']['n']==16
    before=(path/'evaluations.jsonl').read_bytes()
    write(path/'evaluation_scope.json',SCOPE)
    cache_result(path, original)
    with patch('sc2shop.rl.evaluation_metrics.evaluation_result',side_effect=AssertionError('UI must read cached statistics')):
        for chart in (False,True):
            actual=store.compare(['trial'],chart=chart)['trajectories'][0]
            assert len(actual['evaluations'])==1
            assert actual['evaluations'][0]['statistics']['n']==8
            assert actual['evaluations'][0]['statistics']['mean']==13.5
            assert [r['hero'] for r in actual['hero_rankings']['full']['rows']]==['米拉']
            assert actual['evaluation_views']['recent']['cards']['episodes']==8
            assert actual['history_coverage']['full']['completed']==1
    assert (path/'evaluations.jsonl').read_bytes()==before


def test_specialist_publication_reaches_chart_without_projection_cache(tmp_path):
    from sc2shop.rl.evaluation_publication import publish_evaluation
    from sc2shop.rl.dashboard_history import HistoryStore
    from sc2shop.rl.dashboard_transport import ChartTransport
    path=run(tmp_path,'trial',[1,2])
    initialize(path,dict(hero='米拉'))
    original=sample()
    scoped=evaluation_result(original['episodes'][:8],strict=True,update=2,steps=32,
        suite='full',suite_id='specialist',card_pool='formal',policy='argmax')
    publish_evaluation(path,scoped)
    store=HistoryStore(tmp_path)
    with patch('sc2shop.rl.evaluation_metrics.evaluation_result',side_effect=AssertionError('UI must not recalculate')):
        chart=store.compare(['trial'],chart=True)
        trajectory=chart['trajectories'][0]
        assert trajectory['history_coverage']['full']['completed']==1
        assert trajectory['evaluations'][0]['statistics']==scoped['statistics']
        assert trajectory['evaluation_views']['recent']['cards']['episodes']==8
        assert [r['hero'] for r in trajectory['hero_rankings']['full']['rows']]==['米拉']
        assert ChartTransport().encode(chart,{})['trajectories'][0]['evaluations']['count']==1
        # The old point still displays once retention removes its full episodes.
        compact=deepcopy(scoped)
        compact['cases']=[{k:e[k] for k in ('hero','seed','packs')} for e in compact.pop('episodes')]
        write(path/'eval_results/full_u0000002.json',compact)
        assert store.compare(['trial'],chart=True)['trajectories'][0]['history_coverage']['full']['completed']==1
    assert not (path/'evaluation-scope-cache').exists()


def test_partial_or_mixed_cases_cannot_bypass_projection_cache(tmp_path):
    original=sample()
    with pytest.raises(ValueError,match='cache missing'):
        project(original,SCOPE,tmp_path)
    original['episodes']=original['episodes'][:8]
    with pytest.raises(ValueError,match='cache missing'):
        project(original,SCOPE,tmp_path)
