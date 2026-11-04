import json

from sc2shop.rl.dashboard_history import HistoryStore
from sc2shop.rl.dashboard_transport import ChartTransport
from tests.unit.test_dashboard_history import run, write
from tests.unit.test_dashboard_transport import unpack


def test_reference_changes_display_with_delta_but_preserves_selection_and_files(tmp_path):
    path = run(tmp_path, 'student', [1, 2])
    raw = dict(suite='full', status='complete', update=1, steps=16, policy='argmax',
               statistics=dict(mean=90, n=352), rounds={'15': dict(mean=80, n=352)},
               distillation_retention=dict(objective=.9, final_power=.8))
    result = path/'eval_results/full-u1.json'
    write(result, raw)
    store, transport = HistoryStore(tmp_path), ChartTransport()
    first = transport.encode(store.compare(['student'], chart=True), {})['trajectories'][0]
    reference = dict(policy='argmax', objective=120, final_power=100,
                     cases=2816, per_hero=64, run='mixed-eval-20261020')
    write(path/'teacher-baseline-reference.json', reference)
    payload = store.compare(['student'], chart=True)
    row = payload['trajectories'][0]['evaluations'][0]
    assert row['reference_retention'] == dict(objective=.75, final_power=.8)
    assert row['distillation_retention'] == raw['distillation_retention']
    second = transport.encode(payload, {'student': first['cursor']})['trajectories'][0]
    assert not second['reset']
    assert unpack(second['evaluations'])[0]['reference_retention']['objective'] == .75
    assert json.loads(result.read_text()) == raw


def test_teacher_reference_is_ranked_using_all_actual_cases(tmp_path):
    path = run(tmp_path, 'teacher', [0])
    write(path/'config.json', dict(hero_pool=['A', 'B']))
    write(path/'eval_results/full-u0.json',
          dict(suite='full', status='complete', update=0, steps=0, policy='argmax',
               hero_power_statistics={'A': dict(mean=200, n=64), 'B': dict(mean=100, n=64)}))
    ranking = HistoryStore(tmp_path).compare(['teacher'])['trajectories'][0]['hero_rankings']['full']
    assert [(r['hero'], r['episodes']) for r in ranking['rows']] == [('A',64), ('B',64)]
