from unittest.mock import patch

from sc2shop.launching import resume
from sc2shop.launching.gpu import write, read


def test_stop_records_pre_stop_control_for_recovery(tmp_path):
    prior=dict(revision=3,parameters=dict(deadline=12345,entropy=.02))
    write(tmp_path/'training_control.json',prior)
    with patch.object(resume,'alive',return_value=True), patch.object(resume,'current_runtime',return_value=tmp_path), patch.object(resume,'publish_deadline') as publish:
        resume.stop(tmp_path)
    assert publish.call_count==1
    assert read(tmp_path/'auto_recovery/user_stop.json')['recovery_control']==prior


def test_stop_without_controls_preserves_default_budget(tmp_path):
    with patch.object(resume,'alive',return_value=True), patch.object(resume,'current_runtime',return_value=tmp_path), patch.object(resume,'publish_deadline'):
        resume.stop(tmp_path)
    assert read(tmp_path/'auto_recovery/user_stop.json')['recovery_control'] is None
