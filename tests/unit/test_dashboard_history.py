import json
from pathlib import Path
import tempfile
import unittest

from sc2shop.rl.dashboard_history import HistoryStore


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value),encoding='utf8')


def run(root,name,updates,resume=None,code='same',seconds=None):
    path=root/name;path.mkdir()
    write(path/'config.json',dict(envs=2,rollout=8,backend='native',width=208,layers=3,scale=10000))
    write(path/'manifest.json',dict(parameters=1965445,code_hash=code,map_hash='rules',resume=resume))
    write(path/'status.json',dict(update=updates[-1],steps=updates[-1]*16,phase='completed'))
    rows=[dict(update=u,steps=u*16,seconds=seconds(u) if seconds else u*2,entropy=u/1000,
               episodes=[dict(objective=777)]) for u in updates]
    (path/'metrics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf8')
    return path


def test_current_parameters_follow_applied_receipt_not_pending_plan(tmp_path):
    from sc2shop.rl.dashboard import Data
    path=run(tmp_path,'trial',[1,2])
    write(path/'training_control.json',dict(parameters=dict(lr=1e-5,entropy=.9)))
    write(path/'training_control_status.json',dict(applied_at=123,parameters=dict(
        lr=8.55e-5,entropy=0,clip=.2,value_coef=.5)))
    before={p.name:p.read_bytes() for p in path.iterdir()}
    expected=dict(learning_rate=8.55e-5,entropy_coefficient=0,
                  clip_epsilon=.2,value_coefficient=.5,applied_at=123)
    live=Data(tmp_path).live(['trial'])['runs'][0]['status']
    history=HistoryStore(tmp_path).compare(['trial'],chart=True)['trajectories'][0]['status']
    assert live['training_parameters']==history['training_parameters']==expected
    assert {p.name:p.read_bytes() for p in path.iterdir()}==before
    (path/'training_control_status.json').unlink()
    assert 'training_parameters' not in Data(tmp_path).live(['trial'])['runs'][0]['status']


def test_chart_history_keeps_actual_learning_rate_and_entropy_coefficient(tmp_path):
    path=run(tmp_path,'trial',[1,2,3])
    rows=[dict(update=u,steps=u*16,learning_rate=1e-4/u,entropy_coefficient=.08/u)
          for u in (1,2,3)]
    (path/'metrics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf8')
    item=HistoryStore(tmp_path).compare(['trial'],chart=True)['trajectories'][0]
    assert [(r['learning_rate'],r['entropy_coefficient']) for r in item['metrics']]==[
        (r['learning_rate'],r['entropy_coefficient']) for r in rows]


def test_complete_history_not_limited_to_1500_updates(tmp_path):
    run(tmp_path,'long',range(1,1901))
    item=HistoryStore(tmp_path).compare(['long'])['trajectories'][0]
    assert len(item['metrics'])==1900
    assert item['metrics'][0]['steps']==16
    assert item['metrics'][-1]['steps']==30400
    assert all('episodes' not in r for r in item['metrics'])


def test_run_order_uses_start_time_despite_later_directory_writes(tmp_path):
    import os
    old=run(tmp_path,'old',[1])
    new=run(tmp_path,'new',[1])
    write(old/'launch.json',dict(started=100))
    write(new/'run.json',dict(format_version=1,kind='distill',name='new',legacy=True,
                            display=dict(title='New distillation'),started=200))
    os.utime(old,(999,999))
    os.utime(new,(201,201))
    rows=HistoryStore(tmp_path).runs()
    assert [r['name'] for r in rows]==['new','old']
    assert rows[0]['started']==200


def test_incremental_tail_duplicate_and_checkpoint_rollback(tmp_path):
    path=run(tmp_path,'trial',[1,2]);store=HistoryStore(tmp_path)
    assert len(store.compare(['trial'])['trajectories'][0]['metrics'])==2
    row=dict(update=3,steps=48,seconds=6,entropy=.3)
    line=json.dumps(row)
    with (path/'metrics.jsonl').open('a',encoding='utf8') as f:f.write(line)
    assert len(store.compare(['trial'])['trajectories'][0]['metrics'])==2
    with (path/'metrics.jsonl').open('a',encoding='utf8') as f:f.write('\n')
    assert len(store.compare(['trial'])['trajectories'][0]['metrics'])==3
    row['entropy']=.9
    with (path/'metrics.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row)+'\n')
    latest=store.compare(['trial'])['trajectories'][0]['metrics']
    assert len(latest)==3 and latest[-1]['entropy']==.9
    # Supervisor recovery replaces a log with only records <= the checkpoint.
    replacement=path/'metrics.new'
    replacement.write_text(json.dumps(dict(update=1,steps=16,seconds=2))+'\n',encoding='utf8')
    replacement.replace(path/'metrics.jsonl')
    assert len(store.compare(['trial'])['trajectories'][0]['metrics'])==1


def test_resume_across_directories_forms_one_complete_trajectory(tmp_path):
    parent=run(tmp_path,'original',range(1,1601))
    child=run(tmp_path,'continued',range(1501,1701),str(parent/'latest.pt'),seconds=lambda u:(u-1500)*2)
    store=HistoryStore(tmp_path)
    assert [r['name'] for r in store.runs()]==['continued']
    result=store.compare(['original','continued'])['trajectories']
    assert len(result)==1
    item=result[0]
    assert item['members']==['original','continued']
    assert len(item['metrics'])==1700
    assert item['metrics'][1499]['update']==1500 and item['metrics'][1500]['update']==1501
    assert item['metrics'][-1]['training_hours']==3400/3600
    assert item['resume_count']==1


def test_same_directory_resume_preserves_global_steps_and_stitches_time(tmp_path):
    path=run(tmp_path,'same',[1,2,3],resume=str(tmp_path/'same/latest.pt'),seconds=lambda u:{1:20,2:40,3:15}[u])
    item=HistoryStore(tmp_path).compare(['same'])['trajectories'][0]
    assert [r['steps'] for r in item['metrics']]==[16,32,48]
    assert item['metrics'][-1]['training_hours']==55/3600
    assert item['resume_count']==1


def test_different_architecture_or_code_is_not_merged(tmp_path):
    parent=run(tmp_path,'small',[1,2])
    run(tmp_path,'different',[3,4],str(parent/'latest.pt'),code='new-architecture')
    store=HistoryStore(tmp_path)
    assert len(store.runs())==2
    assert len(store.compare(['small','different'])['trajectories'])==2


def test_all_evaluations_failures_and_partial_results_survive(tmp_path):
    path=run(tmp_path,'trial',[1,2])
    rows=[dict(suite='full',update=u,steps=u*16,status='complete',statistics=dict(n=45,mean=u)) for u in range(1601)]
    (path/'evaluations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf8')
    write(path/'eval_results/late.json',dict(suite='full',update=1601,steps=25616,status='failed',failures=1))
    item=HistoryStore(tmp_path).compare(['trial'])['trajectories'][0]
    assert len(item['evaluations'])==1602
    assert item['evaluations'][-1]['status']=='failed'
    assert 'statistics' not in item['evaluations'][-1]


def test_traversal_is_rejected(tmp_path):
    try:
        HistoryStore(tmp_path).compare(['../outside'])
    except ValueError:
        return
    raise AssertionError('Path traversal must be rejected')


def audited_resume(path,parent,update,code,retained=None):
    write(path/'launch.json',dict(fresh_initialization=False,source_checkpoint=str(parent/'latest.pt'),
                                 initial_update=update,initial_steps=update*16))
    write(path/'migration.json',dict(source=str(parent/'latest.pt'),source_update=update,
          source_steps=update*16,code_hash=code,
          retained=retained if retained is not None else ['model','optimizer','schema','spec','update','steps']))


def test_audited_reward_migrations_stitch_self_resumes_and_mark_boundaries(tmp_path):
    parent=run(tmp_path,'original',[1,2,3,4,5,6])
    child=run(tmp_path,'v2',[4,5],str(tmp_path/'v2/latest.pt'),code='reward-v2',seconds=lambda u:100+(u-4)*10)
    audited_resume(child,parent,3,'reward-v2')
    config=json.loads((child/'config.json').read_text('utf8'));config['early_score_weight']=4
    write(child/'config.json',config)
    last=run(tmp_path,'v3',[6,7],str(tmp_path/'v3/latest.pt'),code='reward-v3',seconds=lambda u:200+(u-6)*10)
    audited_resume(last,child,5,'reward-v3')
    config['early_score_weight']=0;config['round_score_weights']=[1]*15
    write(last/'config.json',config)
    store=HistoryStore(tmp_path)
    assert [r['name'] for r in store.runs()]==['v3']
    result=store.compare(['original','v2','v3'])['trajectories']
    assert len(result)==1
    t=result[0]
    assert t['members']==['original','v2','v3']
    assert [r['update'] for r in t['metrics']]==list(range(1,8))
    assert [r['source_run'] for r in t['metrics']]==['original']*3+['v2']*2+['v3']*2
    assert abs(t['metrics'][-1]['training_hours']-326/3600)<1e-12
    assert t['resume_count']==2
    assert [s['steps'] for s in t['transitions']]==[48,80]
    assert all(s['protocol_changed'] for s in t['transitions'])


def test_audited_fork_trims_parent_even_before_child_has_metrics(tmp_path):
    parent=run(tmp_path,'parent',[1,2,3,4,5])
    child=run(tmp_path,'child',[4],str(tmp_path/'child/latest.pt'),code='reward')
    (child/'metrics.jsonl').write_text('',encoding='utf8')
    audited_resume(child,parent,3,'reward')
    t=HistoryStore(tmp_path).compare(['child'])['trajectories'][0]
    assert [r['update'] for r in t['metrics']]==[1,2,3]
    assert t['transitions'][0]['steps']==48


def test_reward_code_only_change_joins_history_and_marks_boundary(tmp_path):
    parent=run(tmp_path,'old',[1,2,3])
    child=run(tmp_path,'new',[4,5],str(tmp_path/'new/latest.pt'),code='new-reward')
    audited_resume(child,parent,3,'new-reward')
    launch=json.loads((child/'launch.json').read_text())
    launch['reward_protocol']='native-selected-buffs-scoring-v4'
    write(child/'launch.json',launch)
    for path,updates in ((parent,[0,3]),(child,[3,5])):
        for update in updates:
            write(path/f'eval_results/full_{update}.json',dict(suite='full',update=update,
                  steps=16*update,status='complete',statistics=dict(n=45,mean=update)))
    item=HistoryStore(tmp_path).compare(['new'])['trajectories'][0]
    assert item['members']==['old','new']
    assert [r['update'] for r in item['metrics']]==[1,2,3,4,5]
    assert item['transitions'][0]['protocol_changed'] is True
    assert item['transitions'][0]['steps']==48
    assert [r['update'] for r in item['evaluations']]==[0,3,5]
    assert item['evaluations'][1]['source_run']=='new'


def test_reward_history_survives_later_audited_performance_migrations(tmp_path):
    parent=run(tmp_path,'old',[1,2,3])
    child=run(tmp_path,'new',[4,5,6],str(tmp_path/'new/latest.pt'),code='performance-2')
    audited_resume(child,parent,3,'reward-v4')
    launch=json.loads((child/'launch.json').read_text())
    launch.update(reward_protocol='reward-v4', first_migration='first.json', second_migration='second.json')
    write(child/'launch.json',launch)
    fields=['config','schema','spec','model','optimizer','workers','update','steps']
    first=dict(passed=True,source_code_hash='reward-v4',code_hash='performance-1',source_update=4,preserved=fields)
    second=dict(passed=True,source_code_hash='performance-1',code_hash='performance-2',source_update=5,preserved=fields)
    write(child/'first.json',first);write(child/'second.json',second)
    def trajectory():return HistoryStore(tmp_path).compare(['new'])['trajectories'][0]
    assert trajectory()['members']==['old','new']
    assert len(trajectory()['metrics'])==6
    assert trajectory()['transitions'][0]['protocol_changed'] is True
    # No unverified/weight-only/broken/out-of-order chain may authorize a join.
    for change in ({'passed':False},{'preserved':['model']},{'source_code_hash':'unrelated'},{'source_update':2}):
        write(child/'second.json',dict(second,**change))
        assert trajectory()['members']==['new']


def test_weight_only_migration_is_not_a_continuation(tmp_path):
    parent=run(tmp_path,'parent',[1,2,3])
    child=run(tmp_path,'child',[4],str(tmp_path/'child/latest.pt'),code='reward')
    audited_resume(child,parent,3,'reward',retained=['model','schema','spec'])
    assert len(HistoryStore(tmp_path).runs())==2


def test_learning_rate_change_with_exact_adam_moments_is_a_continuation(tmp_path):
    parent=run(tmp_path,'parent',[1,2,3])
    child=run(tmp_path,'child',[4],str(tmp_path/'child/latest.pt'),code='reward')
    retained=['model','schema','spec','update','steps']
    audited_resume(child,parent,3,'reward',retained=retained)
    assert len(HistoryStore(tmp_path).runs())==2
    migration=json.loads((child/'migration.json').read_text('utf8'))
    write(child/'migration.json',dict(migration,adam_moments_preserved=True))
    assert [r['members'] for r in HistoryStore(tmp_path).runs()]==[['parent','child']]


def test_separate_stages_keep_own_records_and_shared_time_axis(tmp_path):
    parent=run(tmp_path,'original',[1,2,3])
    child=run(tmp_path,'v2',[4,5],str(tmp_path/'v2/latest.pt'),code='reward-v2',seconds=lambda u:100+(u-4)*10)
    audited_resume(child,parent,3,'reward-v2')
    store=HistoryStore(tmp_path)
    stages=store.runs(separate_stages=True)
    assert len(stages)==2 and all(r['members']==[r['name']] for r in stages)
    assert next(r for r in stages if r['name']=='v2')['ancestors']==['original','v2']
    result=store.compare_stages(['original','v2'])
    assert result['separate_stages'] and len(result['trajectories'])==2
    a,b=result['trajectories']
    assert [r['update'] for r in a['metrics']]==[1,2,3]
    assert [r['update'] for r in b['metrics']]==[4,5]
    assert b['metrics'][0]['steps']==64
    assert abs(b['metrics'][0]['training_hours']-106/3600)<1e-12
    assert not b['transitions']
    assert len(store.compare_stages(['v2'])['trajectories'])==1


class DashboardHistoryTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory(prefix='sc2-dashboard-')
        self.root=Path(self.temporary.name).resolve()
        assert self.root.parent==Path(tempfile.gettempdir()).resolve()

    def tearDown(self):
        self.temporary.cleanup()

    def test_complete_history(self):test_complete_history_not_limited_to_1500_updates(self.root)
    def test_incremental_append_and_rollback(self):test_incremental_tail_duplicate_and_checkpoint_rollback(self.root)
    def test_directory_lineage(self):test_resume_across_directories_forms_one_complete_trajectory(self.root)
    def test_same_directory_resume(self):test_same_directory_resume_preserves_global_steps_and_stitches_time(self.root)
    def test_independent_experiments(self):test_different_architecture_or_code_is_not_merged(self.root)
    def test_evaluation_history_and_failures(self):test_all_evaluations_failures_and_partial_results_survive(self.root)
    def test_invalid_path(self):test_traversal_is_rejected(self.root)
    def test_audited_migrations(self):test_audited_reward_migrations_stitch_self_resumes_and_mark_boundaries(self.root)
    def test_empty_migrated_run(self):test_audited_fork_trims_parent_even_before_child_has_metrics(self.root)
    def test_weight_only_migration(self):test_weight_only_migration_is_not_a_continuation(self.root)
    def test_learning_rate_migration(self):test_learning_rate_change_with_exact_adam_moments_is_a_continuation(self.root)
    def test_separate_stages(self):test_separate_stages_keep_own_records_and_shared_time_axis(self.root)

    def test_reward_channel_migration_preserves_actor_history_with_explicit_critic_reset(self):
        parent=run(self.root,'shares',[1,2,3,4,5])
        child=run(self.root,'power',[4],str(self.root/'power/latest.pt'),code='direct-power')
        audited_resume(child,parent,3,'direct-power',retained=['schema','spec','update','steps'])
        audit=json.loads((child/'migration.json').read_text())
        audit.update(reward_channels_changed=True,passed=True,actor_parameters_exact=True,
                     actor_adam_exact=True,critic_reinitialized=True,controller_reinitialized=True,
                     verified_actor_parameters=25)
        write(child/'migration.json',audit)
        record=HistoryStore(self.root).compare(['power'])['trajectories'][0]
        self.assertEqual(record['members'],['shares','power'])
        self.assertEqual([r['update'] for r in record['metrics']],[1,2,3,4])
        self.assertEqual(record['transitions'][0]['update'],3)
        for field in ('passed','actor_parameters_exact','actor_adam_exact','critic_reinitialized','controller_reinitialized'):
            write(child/'migration.json',dict(audit,**{field:False}))
            self.assertEqual(HistoryStore(self.root).compare(['power'])['trajectories'][0]['members'],['power'])

    def test_map_migration_stitches_history_and_preserves_boundary(self):
        parent=run(self.root,'map13',[1,2,3])
        child=run(self.root,'map16',[4,5],str(self.root/'map16/latest.pt'),code='map16',
                  seconds=lambda u:(u-3)*10)
        audited_resume(child,parent,3,'map16',retained=['config','model','optimizer','spec','update','steps'])
        manifest=json.loads((child/'manifest.json').read_text('utf8'))
        manifest['map_hash']='new-map';write(child/'manifest.json',manifest)
        audit=json.loads((child/'migration.json').read_text('utf8'))
        audit.update(passed=True,schema_migrated=True,schema_payload_unchanged=True,
                     schema_changed_fields=['map','rules_fingerprint','hash'],source_code_hash='same',
                     worker_state_observation_rng_exact=True,policy_logits_values_exact=True,
                     optimizer_restore_exact=True,workers_preserved=2,continuation_transitions_exact=16)
        write(child/'migration.json',audit)
        store=HistoryStore(self.root)
        self.assertEqual([r['name'] for r in store.runs()],['map16'])
        trajectory=store.compare(['map13','map16'])['trajectories'][0]
        self.assertEqual(trajectory['members'],['map13','map16'])
        self.assertEqual([r['update'] for r in trajectory['metrics']],[1,2,3,4,5])
        self.assertEqual([r['steps'] for r in trajectory['metrics']],[16,32,48,64,80])
        self.assertAlmostEqual(trajectory['metrics'][-1]['training_hours'],26/3600)
        self.assertEqual(trajectory['transitions'][0]['steps'],48)
        self.assertTrue(trajectory['transitions'][0]['protocol_changed'])
        stages=store.compare_stages(['map13','map16'])['trajectories']
        self.assertEqual([r['update'] for r in stages[1]['metrics']],[4,5])
        self.assertAlmostEqual(stages[1]['metrics'][0]['training_hours'],16/3600)
        for key,value in (('passed',False),('source_code_hash','wrong'),
                          ('schema_changed_fields',['map','hash','card_features']),
                          ('worker_state_observation_rng_exact',False),
                          ('retained',['config','model','spec','update','steps'])):
            with self.subTest(invalid=key):
                write(child/'migration.json',dict(audit,**{key:value}))
                self.assertEqual(len(store.runs()),2)
        write(child/'migration.json',audit)
        config=json.loads((child/'config.json').read_text('utf8'))
        config['scale']=20000;write(child/'config.json',config)
        self.assertEqual(len(store.runs()),2)

if __name__=='__main__':unittest.main()
