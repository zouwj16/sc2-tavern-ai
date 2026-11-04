import json
from unittest.mock import patch

from sc2shop.launching import resume


def test_interval_resume_preserves_checkpoint_deadline_and_old_runtime(tmp_path):
    old = tmp_path/'old'
    config_path = 'configs/training/launch-distillation.json'
    (old/'configs/training').mkdir(parents=True)
    config = dict(hours=3, evaluation_cycles=128, evaluation_seconds=600, max_cycles=256, environment='environment.json')
    (old/'environment.json').write_text(json.dumps({'hero': ''}))
    (old/config_path).write_text(json.dumps(config))
    run = tmp_path/'run'
    run.mkdir()
    (run/'launch.json').write_text(json.dumps(dict(runtime=str(old))))
    (run/'status.json').write_text(json.dumps(dict(phase='paused', training_seconds=2000)))
    (run/'latest.pt').write_bytes(b'complete-model-adam-worlds-rng-history-checkpoint')

    def source_snapshot(source, target):
        from pathlib import Path
        (Path(target)/'SOURCE_SNAPSHOT.json').write_text(json.dumps(dict(commit='test')))

    plan = dict(gpus=[dict(uuid='original-gpu')], learner_cpus=[0, 1], worker_cpus=[2, 3])
    with patch.object(resume, 'deadline_for', return_value=123456789), \
         patch.object(resume, 'check_seal', return_value='cuda-jax-distillation'), \
         patch.object(resume, 'seal'), \
         patch('sc2shop.launching.jobs.copy_source', side_effect=source_snapshot):
        report = resume.prepare(tmp_path, run, plan, current_code=True,
                                source=tmp_path, evaluation_seconds=300, reset_replay=True, deadline=123456789)
    from pathlib import Path
    updated = json.loads((Path(report['runtime'])/config_path).read_text())
    assert updated['evaluation_seconds'] == 300
    assert updated['evaluation_episodes'] == 4032
    assert updated['reset_replay'] is True and report['reset_replay'] is True
    assert 'evaluation_cycles' not in updated
    assert updated['resume_deadline'] == report['deadline'] == 123456789
    assert updated['max_cycles'] == 256 and updated['resume_stage'] is True
    assert Path(report['checkpoint']).read_bytes() == (run/'latest.pt').read_bytes()
    assert json.loads((old/config_path).read_text()) == config
    assert report['set_aside'] == []
