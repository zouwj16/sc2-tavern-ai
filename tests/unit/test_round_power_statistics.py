from sc2shop.rl.dashboard_history import compact_evaluation
from sc2shop.rl.evaluation_metrics import aggregate


def test_all_rounds_average_and_historical_dashboard_backfill():
    # Historical GPU rows already have summary metrics but use different
    # per-episode base-objective names; backfill only the new power curve.
    episodes = [dict(rounds={str(r): r * factor for r in range(1, 16)},
                     base_rounds={str(r): r for r in range(1, 16)})
                for factor in (10, 20)]
    from sc2shop.rl.evaluation_metrics import round_power_statistics
    result = round_power_statistics(episodes)
    assert set(result) == {str(r) for r in range(1, 16)}
    assert all(result[str(r)]['mean'] == r * 15 for r in range(1, 16))
    assert all(value['n'] == 2 for value in result.values())
    saved = compact_evaluation(dict(status='complete', episodes=episodes,
                                   early_statistics={'mean': 52.5}))
    assert saved['round_power_statistics'] == result
    assert 'episodes' not in saved


def test_incomplete_rounds_do_not_become_zero():
    assert 'round_power_statistics' not in aggregate([
        dict(rounds={r: 10 for r in range(7, 16)})])


def test_extended_evaluation_keeps_rounds_seventeen_and_eighteen():
    from sc2shop.rl.evaluation_metrics import round_power_statistics
    episodes = [dict(rounds={str(r): r * factor for r in range(1, 19)})
                for factor in (10, 20)]
    result = round_power_statistics(episodes)
    assert len(result) == 18
    assert result['18'] == dict(mean=270., n=2)
