import json

import pytest

from scripts.training.hot_parameter_schedule import tick
from sc2shop.rl.training_control import TrainingControl
from tests.unit import test_parameter_schedule as schedule_tests
from types import SimpleNamespace
from unittest.mock import patch


def test_bridge_uses_original_clock_preserves_other_controls_and_yields_to_manual_override(tmp_path):
    job=dict(parameter='entropy',spec=dict(initial=.1,final=.01,seconds=43200,curve='exponential'),
             groups=[dict(name='P',run=str(tmp_path),started=100,deadline=43300)])
    state={};path=tmp_path/'training_control.json'
    def publish(run,parameter,value,revision):
        current=json.loads(path.read_text()) if path.exists() else dict(revision=0,parameters={})
        assert revision==current['revision']
        plan=dict(version=1,revision=revision+1,parameters=dict(current['parameters'],**{parameter:value}))
        path.write_text(json.dumps(plan));return dict(plan=plan)
    assert not tick(job,state,100,publish)
    assert state['groups']['P']['value']==.1
    plan=json.loads(path.read_text());plan['revision']+=1;plan['parameters']['lr']=8e-5;path.write_text(json.dumps(plan))
    assert not tick(job,state,21700,publish)
    assert state['groups']['P']['value']==pytest.approx(.0316227766016838)
    assert json.loads(path.read_text())['parameters']['lr']==8e-5
    # The frozen learner's existing scalar override wins over its old linear entropy schedule.
    config=schedule_tests.ScheduleTests().config();optimizer=SimpleNamespace(param_groups=[dict(lr=1e-4)])
    (tmp_path/'supervisor.json').write_text(json.dumps(dict(deadline=43300)))
    with patch('sc2shop.rl.training_control.time.time',return_value=21700):
        control=TrainingControl(tmp_path,config,optimizer);control.keep_running(1)
    assert config['entropy']==pytest.approx(.0316227766016838)
    assert optimizer.param_groups[0]['lr']==8e-5
    plan=json.loads(path.read_text());plan['revision']+=1;plan['parameters']['entropy']=.07;path.write_text(json.dumps(plan))
    assert tick(job,state,32500,publish)
    assert state['groups']['P']['phase']=='overridden'
    assert json.loads(path.read_text())['parameters']['entropy']==.07


def test_bridge_finishes_at_unchanged_deadline(tmp_path):
    job=dict(parameter='entropy',spec=dict(initial=.1,final=.01,seconds=43200,curve='exponential'),
             groups=[dict(name='T',run=str(tmp_path),started=100,deadline=43290)])
    state={};published=[]
    def publish(run,parameter,value,revision):
        published.append((parameter,value));return dict(plan=dict(revision=revision+1))
    assert tick(job,state,43290,publish)
    assert published==[('entropy',.01)]
    assert state['groups']['T']['started']==100
