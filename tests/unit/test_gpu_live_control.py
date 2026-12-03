import copy
import json
from types import SimpleNamespace
from unittest.mock import patch

from sc2shop.gpu.live_control import LiveControl,initial_plan,supported_plan
from sc2shop.native.rules import load_rules
from sc2shop.native.live_rules import normalize,effective


def profile():
    return dict(lr=2e-5,entropy=.02,clip=.2,gae_lambda=.95,freeze_end_turn=True,
        round_score_weights=[1/15]*15,live_rules_effective=dict(pool_copies={'48':10},reward_values={},
        reward_parameters={'round7_power_floor':5000},buff_coefficients={}))


def test_initial_rules_and_temporary_expiry():
    rules=load_rules();p=profile();plan=initial_plan(p)
    plan['temporary']=[dict(id='value',start_update=2,end_update=4,unit_values={'VikingAssault':333})]
    plan=normalize(plan,rules)
    active,next_change=effective(plan,2,rules);ended,_=effective(plan,4,rules)
    assert active['reward_values']['VikingAssault']==333
    assert next_change==4
    assert ended['reward_values']=={}
    assert ended['pool_copies']=={'48':10}


def test_controls_poll_only_when_due_and_restore(tmp_path):
    applied=[];trainer=SimpleNamespace(updates=0,env=SimpleNamespace(banned_card_sales=(),apply_rules=lambda p,old:applied.append(copy.deepcopy(p))))
    with patch.object(LiveControl,'apply_parameters'):
        control=LiveControl(tmp_path,profile(),trainer)
        with patch.object(type(control.rule_path),'stat',side_effect=AssertionError('hot-path filesystem access')):
            control.sync()
        plan=copy.deepcopy(control.plan);plan['revision']=1;plan['permanent']['card_pool_copies']['48']=99
        control.rule_path.write_text(json.dumps(plan));control.sync(force=True)
        assert applied[-1]['live_rules_effective']['pool_copies']['48']==99
        restored=LiveControl(tmp_path,copy.deepcopy(control.profile),trainer,control.state())
        assert restored.plan==control.plan
        assert restored.profile==control.profile


def test_unsupported_rules_are_explicit():
    import pytest
    p=initial_plan(profile());p['permanent']['hero_probabilities']={'test':1}
    with pytest.raises(ValueError,match='hero_probabilities'):supported_plan(p)


def test_scalar_override_replaces_only_its_schedule():
    from unittest.mock import MagicMock
    from sc2shop.gpu.schedules import entropy_coefficient
    control=LiveControl.__new__(LiveControl)
    control.profile=dict(profile(),entropy=.05,entropy_final=.01,lr_final=1e-5)
    control.supported=('entropy',)
    control.control=SimpleNamespace(plan={'parameters':{'entropy':.02}})
    control.trainer=SimpleNamespace(learner=MagicMock(reference_enabled=False))
    with patch.dict('sys.modules',{'jax':MagicMock(),'jax.numpy':MagicMock()}):
        control.apply_parameters()
    assert control.profile['lr_final']==1e-5
    for seconds in (0,1000,14400):
        assert abs(entropy_coefficient(control.profile,seconds,14400)-.02)<1e-12


def test_direct_control_plan_cannot_bypass_mixed_policy_requirement():
    import pytest
    from unittest.mock import MagicMock
    control=LiveControl.__new__(LiveControl)
    control.profile=dict(profile(),reference_kl_coef=0.)
    control.supported=('reference_kl_coef',)
    control.control=SimpleNamespace(plan={'parameters':{'reference_kl_coef':.3}})
    control.trainer=SimpleNamespace(learner=MagicMock(reference_enabled=True))
    with pytest.raises(ValueError,match='only for explicit'):
        control.apply_parameters()
    assert control.profile['reference_kl_coef']==0.
    control.trainer.learner.set_hyper.assert_not_called()
