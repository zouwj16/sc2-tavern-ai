from collections import Counter
import json
from unittest.mock import patch

import pytest

from sc2shop.native.heroes import SUPPORTED_NAMES as NAMES, hero_for_seed
from sc2shop.rl.evaluation import packs_for_seed, validate_cases
from sc2shop.rl.evaluation_sampling import draw, saved_suite, prepare_job, metadata, PROTOCOL


def config():
    return dict(hero_pool=list(NAMES), packs=None, eval_full_episodes=504, eval_baselines=False)


def test_maintained_training_and_distillation_configs_match_current_default():
    from pathlib import Path
    import json
    from sc2shop.rl.evaluation_sampling import DEFAULT_BUDGET
    root=Path(__file__).resolve().parents[2]
    from sc2shop.native.heroes import SUPPORTED_NAMES
    assert DEFAULT_BUDGET == len(SUPPORTED_NAMES) * 64
    for name in ('ppo.json',):
        production=json.loads((root/'configs/training'/name).read_text('utf8'))
        assert production['config']['eval_episodes']==production['config']['eval_full_episodes']==DEFAULT_BUDGET
        if 'gpu' in production:
            assert production['gpu']['evaluation_episodes'] == DEFAULT_BUDGET
    distill=json.loads((root/'configs/training/distill.json').read_text('utf8'))
    assert distill['evaluation_episodes'] == DEFAULT_BUDGET


def test_draw_is_balanced_and_matches_actual_seed_identity():
    first = draw(config(), entropy='first')
    second = draw(config(), entropy='second')
    assert len(first['cases']) == 504
    assert Counter(c['hero'] for c in first['cases']) == dict.fromkeys(NAMES, 8)
    assert len({c['seed'] for c in first['cases']}) == 504
    assert first['cases'] != second['cases']
    assert first['protocol_id'] == second['protocol_id']
    assert first['case_id'] != second['case_id']
    assert draw(config(), entropy='first') == first
    for c in first['cases']:
        assert c['hero'] == hero_for_seed(c['seed'], NAMES)
        assert c['packs'] == list(packs_for_seed(c['seed']))


def test_retry_preserves_cases_and_next_event_excludes_all_previous(tmp_path):
    first = saved_suite(tmp_path, 'full-u1', config())
    assert first == saved_suite(tmp_path, 'full-u1', config())
    second = saved_suite(tmp_path, 'full-u2', config())
    assert not {c['seed'] for c in first['cases']} & {c['seed'] for c in second['cases']}
    assert metadata(first)['suite_id'] == metadata(second)['suite_id']
    assert metadata(first)['evaluation_case_id'] != metadata(second)['evaluation_case_id']
    changed = dict(config(), hero='阿塔尼斯', hero_pool=None)
    with pytest.raises(ValueError, match='different protocol'):
        saved_suite(tmp_path, 'full-u1', changed)


def test_corrupted_cases_are_not_silently_resampled(tmp_path):
    first = saved_suite(tmp_path, 'full-u1', config())
    first['cases'][0]['seed'] += 1
    from pathlib import Path
    Path(first['manifest']).write_text(json.dumps(first), encoding='utf8')
    with pytest.raises(ValueError, match='altered'):
        saved_suite(tmp_path, 'full-u1', config())


def test_fixed_hero_packs_and_final_partition():
    c = dict(hero='阿塔尼斯', packs=[1, 2, 3, 4, 7, 8])
    dev = draw(c, entropy='dev')
    final = draw(c, entropy='final', final=True)
    from sc2shop.rl.evaluation_sampling import DEFAULT_BUDGET
    assert len(dev['cases']) == len(final['cases']) == DEFAULT_BUDGET
    assert all(x['hero'] == c['hero'] and x['packs'] == c['packs'] for x in dev['cases'])
    assert max(x['seed'] for x in dev['cases']) < min(x['seed'] for x in final['cases'])


def test_old_dispatcher_jobs_adopt_new_policy_without_mutating_original(tmp_path):
    job = dict(run=str(tmp_path), update=1, suite=dict(name='full', cases=[dict(seed=42)]))
    changed = prepare_job(job, config())
    assert len(changed['suite']['cases']) == 504
    assert job['suite']['cases'] == [dict(seed=42)]
    assert prepare_job(changed, config()) == changed
    assert prepare_job(job, dict(hero_pool=None)) == job
    replay = dict(job, preserve_cases=True)
    assert prepare_job(replay, config()) == replay


def test_random_seed_cases_match_native_resets():
    from tests.rule_data import AVAILABLE
    if not AVAILABLE:
        pytest.skip('Native rule data unavailable')
    from sc2shop.native.environment import NativeEconomy
    env = NativeEconomy(hero_pool=NAMES)
    suite = draw(config(), entropy='actual-resets')
    rows = []
    for case in suite['cases']:
        env.reset(case['seed'])
        rows.append(dict(seed=env.state.seed, hero=env.state.hero, packs=list(env.state.packs)))
    validate_cases(suite, rows)


@pytest.mark.parametrize('heroes', [['米拉'],list(NAMES[:16]),list(NAMES)])
@pytest.mark.parametrize('count', [1,88,352,353,704])
def test_total_budget_is_exact_independent_of_hero_count(heroes,count):
    c=dict(hero_pool=heroes,eval_full_episodes=count)
    value=draw(c,entropy='budget')
    counts=Counter(row['hero'] for row in value['cases'])
    assert len(value['cases'])==len({row['seed'] for row in value['cases']})==count
    assert value['hero_case_counts']=={h:counts[h] for h in heroes}
    assert max(value['hero_case_counts'].values())-min(value['hero_case_counts'].values())<=1
    assert metadata(value)['evaluation_budget']==count


@pytest.mark.parametrize('count', [0,-1,True,352.5,'352',None])
def test_invalid_total_budgets_are_rejected(count):
    with pytest.raises(ValueError,match='positive integer'):
        draw(dict(config(),eval_full_episodes=count))


def test_budget_revision_draws_new_cases_without_overwriting_older_event(tmp_path):
    job=dict(run=str(tmp_path),update=1,suite=dict(name='full'))
    small=prepare_job(job,dict(config(),eval_full_episodes=88))
    big=prepare_job(small,dict(config(),eval_full_episodes=504))
    assert small['suite']['count']==88 and big['suite']['count']==504
    assert not {c['seed'] for c in small['suite']['cases']} & {c['seed'] for c in big['suite']['cases']}
    assert prepare_job(big,config())==big
    assert small['suite']['manifest']!=big['suite']['manifest']
