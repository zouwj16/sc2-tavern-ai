import json
from pathlib import Path

import pytest

from sc2shop.native.heroes import IDS, NAMES, SUPPORTED_NAMES, supported_names
from sc2shop.gpu.hero_scope import balanced_heroes, hero_mask


def test_blacklist_filters_old_all_hero_profiles_without_changing_ids():
    profile = {'hero_pool': list(NAMES)}
    assert len(NAMES) == 64 and IDS['扎加拉'] == 64
    assert len(supported_names(profile)) == 63
    assert '扎加拉' not in supported_names(profile)
    assert profile['hero_pool'] == list(NAMES)
    assert balanced_heroes(profile, 126) == [IDS[n] for n in SUPPORTED_NAMES] * 2
    assert hero_mask(profile) == (1 << 63) - 1


def test_blacklist_in_middle_does_not_renumber_other_heroes():
    from unittest.mock import patch
    from sc2shop.native import heroes
    active = tuple(n for n in NAMES if n not in ('副官', '扎加拉'))
    with patch.object(heroes, 'DISABLED_NAMES', ('副官', '扎加拉')), patch.object(heroes, 'SUPPORTED_NAMES', active):
        assert balanced_heroes({}, 3) == [1, 3, 4]
        assert hero_mask({}) == ((1 << 63) - 1) & ~(1 << 1)


@pytest.mark.parametrize('profile', [{'hero': '扎加拉'}, {'hero_pool': ['扎加拉']}])
def test_explicit_disabled_scope_cannot_launch(profile):
    with pytest.raises(ValueError):
        hero_mask(profile)


def test_cpu_training_and_fresh_evaluation_use_same_support_scope():
    from sc2shop.native.environment import NativeEconomy
    from sc2shop.rl.native_environment import NativeTrainingEnv
    from sc2shop.rl.evaluation_sampling import draw
    env = NativeTrainingEnv(hero_pool=NAMES)
    assert env.hero_pool == SUPPORTED_NAMES
    with pytest.raises(ValueError, match='temporarily disabled'):
        NativeTrainingEnv(hero='扎加拉')
    # The mechanic remains accessible to low-level regression diagnostics.
    assert NativeEconomy(hero='扎加拉').hero == '扎加拉'
    sample = draw({'hero_pool': NAMES, 'eval_full_episodes': 126}, entropy='blacklist-test')
    assert set(sample['hero_case_counts']) == set(SUPPORTED_NAMES)
    assert set(sample['hero_case_counts'].values()) == {2}


def test_map_export_registry_does_not_reenable_disabled_hero(tmp_path):
    from sc2shop.galaxy import Program, VM
    from scripts.map_policy.entity.lobby import registry
    identities = {name: [str(index)] for name, index in IDS.items()}
    ranking = {'rows': [{'hero': name, 'rank': i + 1} for i, name in enumerate(SUPPORTED_NAMES)]}
    path = tmp_path / 'registry.galaxy'
    path.write_text(registry(identities, ranking), encoding='utf8')
    vm = VM(Program(path), None)
    values = {}
    vm.overrides.update(IntToString=str,
        DataTableSetInt=lambda scope, key, value: values.__setitem__(key, value),
        DataTableSetBool=lambda scope, key, value: values.__setitem__(key, value))
    vm.call('N5HeroRegistry')
    assert values['N4/hero/64'] == 64
    assert values['N4/enabled/64'] is False
    assert values['N4/enabled/35'] is True
    assert [values[f'N4/test-hero/{i}'] for i in range(63)] == list(range(1, 64))


def test_new_default_budgets_follow_supported_roster():
    root = Path(__file__).resolve().parents[2]
    profile = json.loads((root / 'configs/training/ppo.json').read_text('utf8'))
    distill = json.loads((root / 'configs/training/distill.json').read_text('utf8'))
    assert profile['config']['eval_full_episodes'] == len(SUPPORTED_NAMES) * 64
    assert distill['evaluation_episodes'] == len(SUPPORTED_NAMES) * 64


@pytest.mark.parametrize('names', [NAMES, SUPPORTED_NAMES])
def test_export_ranks_active_heroes_from_old_or_new_evaluations_without_mutating_history(names):
    from scripts.map_policy.entity.lobby import evaluated_ranking
    evaluation = dict(update=7, source_run='run', status='complete', suite='full', policy='argmax',
        card_pool='formal', completion_rate=1, failures=0, source_file='full.json', source_sha256='hash',
        hero_objective_statistics={name: dict(n=64, mean=float(IDS[name])) for name in names})
    result = evaluated_ranking([evaluation], 7)
    assert len(result['rows']) == len(SUPPORTED_NAMES)
    assert all(row['hero'] != '扎加拉' for row in result['rows'])
    assert set(evaluation['hero_objective_statistics']) == set(names)


def test_launch_freezes_filtered_scope_and_rejects_disabled_specialist():
    from sc2shop.launching.gpu import training_profile
    root = Path(__file__).resolve().parents[2]
    profile = json.loads((root / 'configs/training/ppo.json').read_text('utf8'))
    resolved = training_profile(profile)
    assert resolved['hero_pool'] == list(SUPPORTED_NAMES)
    assert profile['config']['hero_pool'] == list(SUPPORTED_NAMES)
    profile['config']['hero'] = '扎加拉'
    with pytest.raises(ValueError, match='temporarily disabled'):
        training_profile(profile)
