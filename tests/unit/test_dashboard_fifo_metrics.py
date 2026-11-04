from sc2shop.rl.dashboard_history import compact_metric


def test_fifo_metrics_keep_measured_throughput_without_legacy_cycle_setting():
    config={'teacher_run_name':'student-eval-20261028-1','learning_rate':.0002,'minibatch':2048}
    row={'supervised_loss':.2,'learning_seconds':2.,'optimizer_samples':1048576,'optimizer_samples_per_second':524288.}
    got=compact_metric(row,'cuda-jax',config)
    assert got['supervised_loss']==.2 and got['optimizer_samples_per_second']==524288.
    assert compact_metric({k:v for k,v in row.items() if k!='optimizer_samples_per_second'},'cuda-jax',config)['optimizer_samples_per_second']==524288.
    missing=compact_metric({'supervised_loss':.2,'learning_seconds':2.},'cuda-jax',config)
    assert 'optimizer_samples_per_second' not in missing
