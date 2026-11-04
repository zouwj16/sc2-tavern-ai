"""Summarize paired difficulty evaluations and render a shareable JPEG chart."""
import argparse
import csv
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    a = p.parse_args()
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font = Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams['axes.unicode_minus'] = False
    archive = a.directory/'paired-scores.npz'
    if archive.exists():
        with np.load(archive) as data:
            rounds, objective, heroes = data['rounds'], data['objective'], data['heroes']
    else:
        results = [json.loads((a.directory/f'level-{i}.json').read_text('utf8')) for i in range(1, 6)]
        episodes = [r['episodes'] for r in results]
        identities = [[(e['seed'], e['hero'], e['packs']) for e in rows] for rows in episodes]
        assert all(x == identities[0] for x in identities)
        rounds = np.array([[[e['rounds'][str(r)] for r in range(1, 16)] for e in rows] for rows in episodes])
        objective = np.array([[e['objective'] for e in rows] for rows in episodes])
        heroes = np.array([e['hero'] for e in episodes[0]])
        np.savez_compressed(archive, rounds=rounds, objective=objective, heroes=heroes,
                            seeds=np.array([e['seed'] for e in episodes[0]]))
    np.testing.assert_array_equal(rounds[:, :, :2], np.broadcast_to(rounds[4:5, :, :2], rounds[:, :, :2].shape))
    final = rounds[:, :, -1]
    # Paired bootstrap within each hero: preserve the balanced hero mixture.
    names = sorted(set(heroes))
    rng = np.random.default_rng(29129)
    indices = np.concatenate([rng.choice(np.flatnonzero(heroes == h),
        (1000, int((heroes == h).sum())), replace=True) for h in names], axis=1)
    records = []
    for i in range(5):
        row = dict(level=i+1, objective=float(objective[i].mean()), final_power=float(final[i].mean()))
        for key, values in (('objective', objective), ('final_power', final)):
            ratio = 100*values[i].mean()/values[4].mean()
            samples = 100*values[i][indices].mean(1)/values[4][indices].mean(1)
            row[key+'_percent'] = float(ratio)
            row[key+'_percent_ci95'] = np.percentile(samples, [2.5, 97.5]).tolist()
        records.append(row)
    (a.directory/'curve.json').write_text(json.dumps(dict(levels=records, paired_cases=True,
        protected_rounds_equal=True, bootstrap='1000 paired resamples within hero'), ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    with (a.directory/'curve.csv').open('w', encoding='utf-8-sig', newline='') as f:
        fields = ['level', 'objective', 'final_power', 'objective_percent', 'final_power_percent']
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore');w.writeheader();w.writerows(records)
    colors = ['#e89a45', '#b9973d', '#419e8c', '#3785c3', '#5b56b7']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for i in range(5):
        axes[0].plot(range(1, 16), rounds[i].mean(0)/10000, color=colors[i], label=f'{i+1}级', linewidth=2)
    axes[0].set(xlabel='回合', ylabel='平均公开战力（万）', title='各难度的逐回合战力', xticks=[1, 3, 5, 7, 9, 11, 13, 15])
    axes[0].legend(frameon=False, ncol=3)
    for key, label, color, marker in [('objective', '综合战力 J', '#287d8e', 'o'),
                                      ('final_power', '第15回合战力', '#7153a0', 's')]:
        means = np.array([r[key+'_percent'] for r in records])
        bounds = np.array([r[key+'_percent_ci95'] for r in records]).T
        axes[1].errorbar(range(1, 6), means, yerr=np.maximum(0, np.vstack((means-bounds[0], bounds[1]-means))),
            color=color, marker=marker, capsize=3, label=label, linewidth=2)
    axes[1].set(xlabel='难度等级', ylabel='相对5级（%）', title='难度与战力：5级 = 100%', xticks=range(1, 6))
    axes[1].legend(frameon=False)
    for axis in axes:
        axis.grid(alpha=.15);axis.spines[['top', 'right']].set_visible(False)
    fig.suptitle('AI+7 正式学生 · 难度1–5战力曲线', fontsize=16)
    fig.supxlabel('每级49英雄×64局 · 相同开局 · 正式卡池 · GPU模拟地图难度规则；误差棒为配对95%区间', fontsize=9)
    fig.savefig(a.directory/'difficulty-curve.jpg', dpi=160, pil_kwargs={'quality': 92})
    print(json.dumps(records, ensure_ascii=False))


if __name__ == '__main__':
    main()
