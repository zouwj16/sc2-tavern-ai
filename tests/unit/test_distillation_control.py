import json
from sc2shop.gpu.distillation_control import Deadline


class Clock:
    seconds=1000
    def time(self): return self.seconds
    def monotonic(self): return self.seconds-900


def publish(folder,revision,deadline):
    (folder/'training_control.json').write_text(json.dumps(dict(
        version=1,revision=revision,parameters=dict(deadline=deadline))))


def test_extension_survives_original_hour_limit_and_reports_application(tmp_path):
    clock=Clock();timer=Deadline(tmp_path,1,clock)
    publish(tmp_path,1,8200)
    clock.seconds=4599;assert timer.active()
    clock.seconds=4601;assert timer.active()
    receipt=json.loads((tmp_path/'training_control_status.json').read_text())
    assert receipt['deadline']==8200 and receipt['applied_revision']==1
    assert receipt['supported']==['deadline','lr']
    clock.seconds=8200;assert not timer.active()


def test_resume_ignores_prior_session_stop_but_applies_new_stop(tmp_path):
    publish(tmp_path,4,900)
    clock=Clock();timer=Deadline(tmp_path,1,clock)
    assert timer.active() and timer.deadline==4600
    publish(tmp_path,5,1002)
    clock.seconds=1001;assert timer.active()
    clock.seconds=1002;assert not timer.active()


def test_learning_rate_change_preserves_deadline_and_survives_resume(tmp_path):
    clock=Clock();timer=Deadline(tmp_path,2,clock,deadline=7000)
    (tmp_path/'training_control.json').write_text(json.dumps(dict(version=1,revision=1,parameters=dict(lr=3e-5))))
    assert timer.active() and timer.learning_rate==3e-5 and timer.deadline==7000
    receipt=json.loads((tmp_path/'training_control_status.json').read_text())
    assert receipt['parameters']==dict(deadline=7000,lr=3e-5)
    clock.seconds=2000
    resumed=Deadline(tmp_path,2,clock,deadline=7000)
    assert resumed.learning_rate==3e-5 and resumed.deadline==7000
    clock.seconds=7000;assert not resumed.active()
