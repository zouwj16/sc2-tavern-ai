import json

import pytest

from sc2shop.gpu.distillation_initial_metrics import initial_metrics
from sc2shop.rl.dashboard_history import HistoryStore


def test_reconstruct_initial_loss_only_for_matching_objective():
    measured=dict(policy_kl=.08, hard_ce=.2, value_mse=.06, action_agreement=.9)
    row=initial_metrics(measured,dict(learning_rate=.0002,hard_weight=.25,value_weight=.5))
    assert row['supervised_loss']==pytest.approx(.14)
    assert row['fixed_policy_kl']==row['sample_policy_kl']==.08
    assert 'optimizer_samples_per_second' not in row
    assert 'supervised_loss' not in initial_metrics(measured,dict(learning_rate=.0002,error_weight=2))
    assert initial_metrics(dict(measured,supervised_loss=.3),dict(learning_rate=.0002,error_weight=2))['supervised_loss']==.3


def test_sidecar_appears_without_rewriting_or_restarting_log(tmp_path):
    run=tmp_path/'student';run.mkdir()
    (run/'config.json').write_text('{}')
    log=run/'metrics.jsonl'
    original=json.dumps(dict(update=512,steps=262144,seconds=108,supervised_loss=.2))+'\n'
    log.write_text(original)
    store=HistoryStore(tmp_path)
    assert [r['update'] for r in store._log('student','metrics')]==[512]
    baseline=initial_metrics(dict(policy_kl=.08),dict(learning_rate=.0002))
    (run/'initial-metrics.json').write_text(json.dumps(baseline))
    rows=store._log('student','metrics')
    assert [r['update'] for r in rows]==[0,512]
    assert rows[0]['seconds']==0 and rows[1]['seconds']==108
    assert log.read_text()==original
    with log.open('a') as f:f.write(json.dumps(dict(update=1024,steps=524288,seconds=111))+'\n')
    assert [r['update'] for r in store._log('student','metrics')]==[0,512,1024]
    with log.open('a') as f:f.write(json.dumps(dict(update=0,steps=0,seconds=0,fixed_policy_kl=.09))+'\n')
    assert [r['update'] for r in store._log('student','metrics')].count(0)==1
    assert next(r for r in store._log('student','metrics') if r['update']==0)['fixed_policy_kl']==.09
