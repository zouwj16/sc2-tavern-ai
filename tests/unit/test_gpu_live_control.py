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


def test_time_scheduled_race_guidance_expires_and_survives_resume(tmp_path):
    from sc2shop.launching.gpu import training_profile
    from sc2shop.native.live_rules import empty_plan, next_change_seconds
    from sc2shop.rl.evaluation_scoring import permanent_scoring
    rules=load_rules()
    raw_plan=empty_plan()
    raw_plan['permanent']['round_score_weights']=[1/15]*15
    raw_plan['temporary']=[dict(id='race-guidance',start_seconds=0.,end_seconds=3600.,fade_seconds=0.,
                                card_race_multipliers=dict(terran=.5,zerg=.5,neutral=.5))]
    env_profile=training_profile(dict(config=dict(lr=1e-4,lr_final=1.5e-5,entropy=.04,entropy_final=.01,
        clip=.2,gae_lambda=.95,freeze_end_turn=True,round_score_weights=[1/15]*15,reference_kl_coef=0.),
        initial_live_rules=raw_plan))
    assert env_profile['live_rules_effective']['card_race_multipliers']==dict(terran=.5,zerg=.5,neutral=.5)
    assert 'card_race_multipliers' not in permanent_scoring(env_profile)['live_rules_effective']
    assert next_change_seconds(env_profile['initial_live_rules'],0.)==3600.
    assert next_change_seconds(env_profile['initial_live_rules'],3600.) is None

    applied=[];trainer=SimpleNamespace(updates=0,env=SimpleNamespace(banned_card_sales=(),
        apply_rules=lambda p,old:applied.append(copy.deepcopy(p['live_rules_effective']))))
    with patch.object(LiveControl,'apply_parameters'):
        control=LiveControl(tmp_path,copy.deepcopy(env_profile),trainer,training_seconds=0.)
        assert control.applied['card_race_multipliers']==dict(terran=.5,zerg=.5,neutral=.5)
        assert control.next_change_seconds==3600.
        # Before 1 hour: stays active, no filesystem polling.
        with patch.object(type(control.rule_path),'stat',side_effect=AssertionError('hot-path filesystem access')):
            control.sync(training_seconds=3599.9)
        assert control.applied['card_race_multipliers']==dict(terran=.5,zerg=.5,neutral=.5)
        # Resume before 1 hour preserves the timed temporary layer.
        restored=LiveControl(tmp_path,copy.deepcopy(control.profile),trainer,control.state(),training_seconds=1800.)
        assert restored.applied['card_race_multipliers']==dict(terran=.5,zerg=.5,neutral=.5)
        assert restored.next_change_seconds==3600.
        # At 1.0 training hour: immediately due even without poll expiry, restores all races to 1.0.
        with patch.object(restored.control,'refresh',side_effect=AssertionError('should not poll before interval')):
            restored.sync(training_seconds=3600.)
        assert 'card_race_multipliers' not in restored.applied
        assert restored.next_change_seconds is None
        assert 'card_race_multipliers' not in applied[-1]
        status=json.loads((tmp_path/'live_rules_status.json').read_text('utf8'))
        assert status['next_schedule_seconds'] is None
        assert 'card_race_multipliers' not in status['desired']


def test_prepare_train_race_guidance_and_lr_overrides(tmp_path):
    import pytest, torch
    from sc2shop.launching.gpu import prepare_train, write
    from sc2shop.gpu.structured_policy import make_policy
    from sc2shop.native.live_rules import empty_plan
    kind='entity-heromem-rewardids-roleids-rich-countdense-menuvocab-legacy-2'
    model=make_policy(1378,244,256,kind,128,64,ffn_width=128,policy_units=244)
    init=tmp_path/'init.pt'
    torch.save(dict(model={k:v.detach().clone() for k,v in model.state_dict().items()},
        architecture=dict(kind='gpu-'+kind,features=1378,width=256,token_width=128,hero_count=64,ffn_width=128)),init)
    plan=dict(gpus=[dict(uuid='GPU-0')],learner_cpus=[0,1])
    for lane,target in (('P','protoss'),('T','terran'),('Z','zerg'),('N','neutral')):
        rt=tmp_path/f'rt-{lane}';(rt/'configs/training').mkdir(parents=True)
        raw_rules=empty_plan();raw_rules['permanent']['round_score_weights']=[1/15]*15
        write(rt/'profile.json',dict(
            config=dict(lr=3e-5,lr_final=3e-5,entropy=.04,entropy_final=.01,clip=.2,gae_lambda=.95,
                        freeze_end_turn=True,round_score_weights=[1/15]*15,reference_kl_coef=0.),
            gpu=dict(batch=32,rollout=8,minibatch=16,epochs=1,seed=0,evaluation_seconds=300,
                     checkpoint_seconds=180,log_seconds=30),
            initial_live_rules=raw_rules))
        req=dict(profile='profile.json',initialization=str(init),root=str(tmp_path),storage_root='runs',
                 name=f'race-{lane.lower()}-rl-20261204',lane=lane,hours=8.,lr=1e-4,lr_final=1.5e-5,
                 race_guidance_hours=1.,race_guidance_multiplier=.5)
        cfg_path=prepare_train(rt,req,plan)
        cfg=json.loads(cfg_path.read_text('utf8'))
        env=cfg['environment']
        assert env['lr']==1e-4 and env['lr_final']==1.5e-5 and env['reference_kl_coef']==0.
        expected={r:.5 for r in ('terran','zerg','protoss','neutral') if r!=target}
        assert env['live_rules_effective']['card_race_multipliers']==expected
        assert env['initial_live_rules']['temporary'][0]['end_seconds']==3600.
        assert env['initial_live_rules']['temporary'][0]['card_race_multipliers']==expected
    # Reject invalid combination with balanced_reward.
    rt_bad=tmp_path/'rt-bad';rt_bad.mkdir()
    raw_rules=empty_plan();raw_rules['permanent']['round_score_weights']=[1/15]*15
    write(rt_bad/'profile.json',dict(
        config=dict(lr=3e-5,lr_final=3e-5,entropy=.04,entropy_final=.01,clip=.2,gae_lambda=.95,
                    freeze_end_turn=True,round_score_weights=[1/15]*15,reference_kl_coef=0.),
        gpu=dict(batch=32,rollout=8,minibatch=16,epochs=1,seed=0,evaluation_seconds=300,
                 checkpoint_seconds=180,log_seconds=30),
        initial_live_rules=raw_rules))
    with pytest.raises(ValueError,match='balanced-reward'):
        prepare_train(rt_bad,dict(profile='profile.json',initialization=str(init),root=str(tmp_path),
            storage_root='runs',name='race-p-rl-20261204-2',lane='P',hours=8.,
            balanced_reward=True,race_guidance_hours=1.),plan)


def test_time_and_update_temporary_validation():
    import pytest
    from sc2shop.native.live_rules import empty_plan
    rules=load_rules()
    bad_mix=empty_plan();bad_mix['temporary']=[dict(id='mix',start_update=0,end_update=10,end_seconds=60.,card_race_multipliers={'zerg':.5})]
    with pytest.raises(ValueError,match='mix'):normalize(bad_mix,rules)
    bad_overlap=empty_plan();bad_overlap['temporary']=[
        dict(id='a',start_seconds=0.,end_seconds=100.,card_race_multipliers={'zerg':.5}),
        dict(id='b',start_seconds=50.,end_seconds=150.,card_race_multipliers={'zerg':.8})]
    with pytest.raises(ValueError,match='Overlapping'):normalize(bad_overlap,rules)
    bad_unit_mix=empty_plan();bad_unit_mix['temporary']=[
        dict(id='a',start_seconds=0.,end_seconds=100.,card_race_multipliers={'zerg':.5}),
        dict(id='b',start_update=10,end_update=20,card_race_multipliers={'zerg':.8})]
    with pytest.raises(ValueError,match='share update or time units'):normalize(bad_unit_mix,rules)
