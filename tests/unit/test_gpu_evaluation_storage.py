import json
from sc2shop.gpu.evaluation_storage import compact_history
from sc2shop.rl.evaluation_publication import publish_evaluation


def test_compaction_preserves_curves_and_case_identity(tmp_path):
    for update in range(13):
        publish_evaluation(tmp_path, dict(suite='full', suite_id=str(update), update=update,
            steps=update*100, status='complete', publication={'complete':True},
            statistics={'mean':42., 'n':1}, hero_race_statistics={'A':{'card_shares':[0,1,0,0]}},
            episodes=[dict(seed=update, hero='A', packs=[1,2], rounds={'15':42.})]))
    compact_history(tmp_path)
    records=[json.loads(p.read_text()) for p in sorted((tmp_path/'eval_results').glob('*.json'))]
    assert len(records)==13
    assert sum('episodes' in row for row in records)==10
    assert records[0]['cases']==[dict(seed=0,hero='A',packs=[1,2])]
    assert all(row['statistics']['mean']==42. for row in records)
    assert all(row['hero_race_statistics']['A']['card_shares']==[0,1,0,0] for row in records)
    compact_history(tmp_path)
    assert records==[json.loads(p.read_text()) for p in sorted((tmp_path/'eval_results').glob('*.json'))]


def test_completed_enrichment_clears_missing_metric_list(tmp_path):
    record=dict(suite='full',suite_id='same',update=0,steps=0,status='complete',missing_metrics=['raw_power'])
    path=publish_evaluation(tmp_path,record)
    publish_evaluation(tmp_path,dict(record,missing_metrics=[],base_rounds={'15':{'mean':12}}))
    assert json.loads(path.read_text())['missing_metrics']==[]
