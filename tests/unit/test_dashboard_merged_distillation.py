import json

from sc2shop.rl.dashboard_history import HistoryStore, compact_metric
from sc2shop.rl.dashboard_transport import evaluation_rows


def test_online_loss_is_not_legacy_cross_entropy():
    row=compact_metric(dict(update=128,supervised_loss=.3,learning_seconds=.5), 'cuda-jax',
        dict(teacher_run_name='teacher',learning_rate=.0001,minibatch=2048,updates_per_cycle=128))
    assert row['supervised_loss']==.3
    assert 'legacy_soft_ce_loss' not in row
    assert row['optimizer_samples_per_second']==524288


def test_late_comparison_publication_refreshes_cached_evaluation(tmp_path):
    run=tmp_path/'student'
    (run/'eval_results').mkdir(parents=True)
    (run/'gpu_config.json').write_text(json.dumps(dict(teacher_run_name='teacher')))
    (run/'eval_results/full_u0000000.json').write_text(json.dumps(dict(
        suite='full',status='complete',update=0,steps=0)))
    store=HistoryStore(tmp_path)
    assert 'distillation_retention' not in store._evaluations('student')[0]
    summary=dict(results=dict(teacher=dict(objective=100,final_power=200),
        student=dict(objective=70,final_power=120)),ratios=dict(objective=.7,final_power=.6),episodes=392)
    (run/'initial-0.json').write_text(json.dumps(summary))
    rows=store._evaluations('student')
    assert rows[0]['distillation_retention']==summary['ratios']
    projected=evaluation_rows(rows)[0]
    assert projected['distillation_comparison']['teacher_run']=='teacher'
    assert projected['distillation_comparison']['results']==summary['results']
    assert projected['distillation_comparison']['episodes']==392
