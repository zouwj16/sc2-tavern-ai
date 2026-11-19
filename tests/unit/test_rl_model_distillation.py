"""User-supplied RL runs through the real frozen-runtime preparation boundary."""
import copy
import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest
import torch

from sc2shop.launching import gpu, jobs
from sc2shop.launching.rl_models import BASE, SPECIALISTS, configure, file_hash, parse_models

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))


def model(path, marker=1):
    path.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(model={'hero.weight':torch.full((65,32),float(marker))},
                    architecture=dict(kind='gpu-entity-heromem-test',width=128,hero_count=64),
                    optimizer={'unneeded':torch.ones(500)},worlds=torch.ones(500),update=marker),path)
    return str(path)


def fixture(root):
    runtime=root/'releases/job';runtime.mkdir(parents=True)
    (runtime/'configs/training').mkdir(parents=True)
    template=json.loads((ROOT/'configs/training/distill.json').read_text('utf8'))
    template.update(student=model(root/'models/student.pt'),student_sha256=file_hash(root/'models/student.pt'),
                    environment='env.json',calibrated_router='stale-router.json',
                    calibrated_router_sha256='stale',teacher_baseline='stale-baseline.json',
                    continuation='old-full-checkpoint.pt',resume_stage=True,fixed_router={'teacher_sha256':['old']})
    # Registered defaults: the four race teachers plus one optional specialist.
    template['teachers']=template['teachers']+[dict(name='swann',hero=SPECIALISTS['swann'])]
    for entry in template['teachers']:
        entry['checkpoint']=model(root/'defaults'/f'{entry["name"]}.pt')
        entry['sha256']=file_hash(entry['checkpoint'])
    values=[]
    for i,role in enumerate(BASE):
        model(root/'runs'/f'new-{role}'/'best.pt',i+10)
        model(root/'runs'/f'new-{role}'/'last.pt',99)
        values.append(f'{role}=new-{role}')
    request=dict(root=str(root),storage_root='runs',name='mixed-distill-test',hours=1,
                 distill_config='recipe.json',rl_models=parse_models(values))
    gpu.write(runtime/'recipe.json',template)
    gpu.write(runtime/'env.json',{'hero':''})
    return runtime,template,request


def test_one_production_recipe_defines_the_neutral_interval():
    config=json.loads((ROOT/'configs/training/distill.json').read_text('utf8'))
    assert {p.name for p in (ROOT/'configs/training').glob('distill*.json')}=={
        'distill.json','distill_environment.json'}
    assert config['router_target']==[.925/3]*3+[.075]
    assert config['neutral_share_range']==[.07,.08]


def test_new_specialists_are_merged_from_registry_and_cli(tmp_path):
    runtime,template,request=fixture(tmp_path)
    path=model(tmp_path/'defaults/infestor.pt',51)
    template['teachers'].append(dict(name='infestor',hero='感染虫',checkpoint=path))
    path=model(tmp_path/'defaults/archon.pt',53)
    template['teachers'].append(dict(name='archon',hero='执政官',checkpoint=path,sha256=file_hash(path)))
    path=model(tmp_path/'new-kerrigan.pt',52)
    medic=model(tmp_path/'new-medic.pt',54)
    overlord=model(tmp_path/'new-overlord.pt',55)
    disruptor=model(tmp_path/'new-disruptor.pt',56)
    request['rl_models']=parse_models([f'{role}={source}' for role,source in request['rl_models'].items()]
                                      + [f'kerrigan={path}', f'medic={medic}',
                                         f'overlord={overlord}', f'disruptor={disruptor}'])
    config=configure(template,runtime,request)
    assert [(t['name'],t['hero']) for t in config['teachers'][4:]]==[
        ('swann','斯旺'),('infestor','感染虫'),('kerrigan','凯瑞甘'),('archon','执政官'),('medic','医疗兵'),
        ('overlord','王虫'),('disruptor','干扰者')]
    origins=gpu.read(runtime/'RL_MODELS.json')['models']
    assert origins['infestor']['update']==51 and origins['kerrigan']['update']==52
    assert origins['infestor']['source_sha256']==file_hash(tmp_path/'defaults/infestor.pt')
    assert origins['archon']['update']==53 and origins['medic']['update']==54
    assert origins['overlord']['update']==55 and origins['disruptor']['update']==56
    assert '7 专项' in config['teacher_display_detail']


def test_supplied_runs_take_best_freeze_weights_and_prepare_sealed_job(tmp_path):
    runtime,template,request=fixture(tmp_path)
    # A registered specialist may be replaced and another added in the same command; no global recipe edit.
    request['rl_models']['swann']=model(tmp_path/'models/new-swann.pt',42)
    request['rl_models']['reaper']=model(tmp_path/'models/new-reaper.pt',43)
    before=copy.deepcopy(template)
    path=gpu.prepare_distill(runtime,request,dict(gpus=[{'uuid':'gpu-test'}],learner_cpus=[0,1]))
    config=gpu.read(path);origins=gpu.read(runtime/'RL_MODELS.json')['models']
    assert gpu.check_seal(runtime)=='cuda-jax-distillation'
    assert [t['name'] for t in config['teachers']]==[*BASE,'swann','reaper']
    assert [t['hero'] for t in config['teachers'][4:]]==[SPECIALISTS['swann'],SPECIALISTS['reaper']]
    assert config['sampling_control']['specialist_multiplier']==4.
    assert config['specialist_hard_weight']==.75
    assert origins['T']['update']==10 and origins['swann']['update']==42
    for record in origins.values():
        state=torch.load(record['checkpoint'],weights_only=False)
        assert set(state)=={'model','architecture'} # no PPO worlds or optimizer copies
        assert record['sha256']==file_hash(record['checkpoint'])
    assert not any(k.startswith(('fixed_router','calibrated_router','teacher_baseline','continuation','resume_')) for k in config)
    assert config['router_scales']==[1.]*4 and config['router_target']==before['router_target']
    assert config['neutral_share_range']==[.07,.08]
    from sc2shop.native.heroes import SUPPORTED_NAMES as NAMES
    assert config['evaluation_episodes']==len(NAMES)*64
    for key in ('batch','rollout','minibatch','learning_passes','replay_capacity','learning_rate_decay','learning_rate_final',
                'replay_mode','replay_decisions_only','router_backend','router_chunk','xla_flags'):
        assert config[key]==before[key]
    assert gpu.read(runtime/'recipe.json')==before
    # Source runs may receive a later checkpoint; the sealed teacher is fixed.
    source=Path(origins['T']['source']);source.unlink();model(source,77)
    assert torch.load(origins['T']['checkpoint'],weights_only=False)['model']['hero.weight'][0,0]==10
    gpu.check_seal(runtime)


def test_student_override_and_new_batches_are_independent(tmp_path):
    runtime,template,request=fixture(tmp_path)
    request['student']=model(tmp_path/'models/chosen-student.pt',123)
    config=configure(template,runtime,request)
    assert torch.load(config['student'],weights_only=False)['model']['hero.weight'][0,0]==123
    assert gpu.read(runtime/'RL_MODELS.json')['models']['student']['source']==request['student']


def test_new_teacher_batch_preserves_requested_router_target(tmp_path):
    runtime,template,request=fixture(tmp_path)
    template.update(router_target=[.31,.31,.31,.07],confirmation_tolerance=.009)
    config=configure(template,runtime,request)
    assert config['router_target']==[.31,.31,.31,.07]
    assert gpu.read(runtime/'RL_MODELS.json')['router_target']==config['router_target']
    from sc2shop.gpu.router_calibration import acceptable
    assert acceptable([.31,.31,.31,.07],config['router_target'],config['confirmation_tolerance'])
    assert not acceptable([.30,.31,.31,.08],config['router_target'],config['confirmation_tolerance'])


def test_open_recipe_pins_a_student_without_a_pre_registered_hash(tmp_path):
    runtime,template,request=fixture(tmp_path)
    template.pop('student_sha256')
    config=configure(template,runtime,request)
    assert config['student_sha256']==file_hash(config['student'])


def test_specialists_are_optional_without_registered_defaults(tmp_path):
    runtime,template,request=fixture(tmp_path)
    template['teachers']=[t for t in template['teachers'] if not t.get('hero')]
    config=configure(template,runtime,request)
    assert [teacher['name'] for teacher in config['teachers']]==list(BASE)


def test_required_private_specialists_cannot_silently_disappear(tmp_path):
    runtime,template,request=fixture(tmp_path)
    template['required_specialists']=True
    with pytest.raises(ValueError,match='Missing registered specialist'):
        configure(template,runtime,request)
    request['base_only']=True
    config=configure(template,runtime,request)
    assert [teacher['name'] for teacher in config['teachers']]==list(BASE)


def test_base_only_does_not_read_specialist_checkpoints(tmp_path):
    runtime,template,request=fixture(tmp_path)
    for teacher in template['teachers']:
        if teacher.get('hero'):Path(teacher['checkpoint']).unlink()
    request['base_only']=True
    path=gpu.prepare_distill(runtime,request,dict(gpus=[{'uuid':'gpu-test'}],learner_cpus=[0,1]))
    config=gpu.read(path)
    assert [teacher['name'] for teacher in config['teachers']]==list(BASE)
    assert not any(teacher['hero'] for teacher in config['teachers'])
    assert set(gpu.read(runtime/'RL_MODELS.json')['models'])=={*BASE,'student'}
    assert 'sampling_control' not in config and 'specialist_hard_weight' not in config


@pytest.mark.parametrize('profile_name,anchored', [('ppo', False), ('student_finetune', True)])
def test_balanced_ppo_preparation_only_anchors_explicit_mixed_finetuning(tmp_path, profile_name, anchored):
    runtime,template,request=fixture(tmp_path)
    checkpoint=torch.load(template['student'],weights_only=False)
    checkpoint.update(steps=100,router_scales=torch.tensor([1.,.9,.8,.7]))
    torch.save(checkpoint,template['student'])
    profile=json.loads((ROOT/f'configs/training/{profile_name}.json').read_text('utf8'))
    gpu.write(runtime/'profile.json',profile)
    request.update(initialization=template['student'],profile='profile.json',balanced_reward=True)
    from contextlib import ExitStack
    with ExitStack() as stack:
        stack.enter_context(patch('sc2shop.gpu.hero_scope.prepare_hero_slots',side_effect=lambda saved:(saved,None)))
        stack.enter_context(patch('sc2shop.gpu.hero_scope.validate_model_scope'))
        config=gpu.read(gpu.prepare_train(runtime,request,dict(gpus=[{'uuid':'gpu-test'}],learner_cpus=[0,1])))
    assert config['value_warmup'] is True
    assert config['environment']['reference_kl_decay_seconds']==0
    assert bool(config['environment']['reference_kl_coef']) is anchored
    assert config['environment']['live_rules_effective']['card_race_multipliers']==dict(zip(
        ('terran','protoss','zerg','neutral'),checkpoint['router_scales'].tolist()))


@pytest.mark.parametrize('values',[
    ['T=t','P=p','Z=z'],['T=t','P=p','Z=z','N=n','T=x'],
    ['T=t','P=p','Z=z','N=n','unknown=x'],['T=','P=p','Z=z','N=n']])
def test_bad_model_lists_are_refused(values):
    with pytest.raises(ValueError):parse_models(values)


def test_input_errors_are_clear_and_no_last_fallback(tmp_path):
    runtime,template,request=fixture(tmp_path)
    (tmp_path/'runs/new-T/best.pt').unlink()
    with pytest.raises(ValueError,match='require best.pt'):configure(template,runtime,request)
    request['rl_models']['T']=model(tmp_path/'teacher.pt')
    bad=tmp_path/'defaults/swann.pt';bad.unlink();model(bad,88)
    with pytest.raises(ValueError,match='checksum'):configure(template,runtime,request)


def test_cli_request_and_remote_forwarding_keep_model_list_separate():
    import start
    args=['distill','--rl-models','T=run-t','P=/path with spaces/P.pt','Z=z','N=n',
          'reaper=hero-reaper','--student','student-run','--hours','2']
    options=vars(start.parser().parse_args(args))
    defaults=json.loads((ROOT/'configs/launch/defaults.json').read_text('utf8'))
    defaults['remote']=dict(host='user@gpu-host',port=22,root='/srv/sc2',python='python3')
    request=jobs.make_request(options,defaults)
    assert request['rl_models']['P']=='/path with spaces/P.pt' and request['student']=='student-run'
    assert request['hours']==2 and request['max_restarts']==3
    with patch.object(start,'upload',return_value='/staged'),patch.object(start,'remote_command',side_effect=lambda r,a:a),patch.object(start.subprocess,'call',return_value=0) as called:
        assert start.run_remote(options,defaults)==0
    command=called.call_args.args[0];at=command.index('--rl-models')
    assert command[at+1:at+6]==options['rl_models']
    with pytest.raises(SystemExit):start.parser().parse_args(args+['--dataset','data'])
