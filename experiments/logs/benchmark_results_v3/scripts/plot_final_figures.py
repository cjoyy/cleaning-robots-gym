"""Final figures from eval/eval_primary.csv (sampling for PPO/TRPO/A2C/SAC, argmax for DQN, random initial battery,
10 episodes per model, frozen policy at the 10/20/30/40M checkpoints).
1. bars_*.png  : grouped bars, rows = checkpoint (10M-40M), columns = grid, 5 algorithms per panel.
                 Bars = mean over 10 seeds of the per-seed episode mean, whiskers = std between seeds. Linear y axes.
2. lines_*.png : x = checkpoint, median + IQR over seeds, 2x3 layout with a legend panel (linear y).
Metrics: dirt (remaining dirt, % of initial), dep (depletions per episode), ret (episode return, raw env reward).
Per-seed numbers behind every figure are written to eval/figure_data_primary.csv."""
import csv, os, collections
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

EVAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'eval')
ALGOS = ['ppo', 'trpo', 'a2c', 'dqn', 'sac']; GRIDS = [14, 20, 25, 40, 50]; CKS = ['10m', '20m', '30m', '40m']
COLORS = dict(ppo='#0072B2', trpo='#D55E00', a2c='#009E73', dqn='#CC79A7', sac='#E69F00')
LABEL = lambda a: a.upper() + (' (argmax)' if a == 'dqn' else '')
METRIC = dict(dirt=0, dep=1, ret=2)
rows = list(csv.DictReader(open(os.path.join(EVAL, 'eval_primary.csv'))))
per, init = collections.defaultdict(list), {}
for r in rows:
    if r['mode'] == ('argmax' if r['algo'] == 'dqn' else 'sample') and r['battery'] == 'random':
        per[(r['algo'], int(r['grid']), r['ckpt'], int(r['seed']))].append((float(r['final_dirt']), float(r['depletions']), float(r['return'])))
        init[int(r['grid'])] = float(r['initial_dirt'])
seeds = {}  # (algo, grid, ckpt) -> array [n_seed, 3]: remaining dirt %, depletions, return
for a in ALGOS:
    for g in GRIDS:
        for c in CKS:
            v = [np.mean(per[(a, g, c, s)], axis=0) for s in range(10) if (a, g, c, s) in per]
            if v: v = np.array(v); v[:, 0] = v[:, 0] / init[g] * 100; seeds[(a, g, c)] = v
present = [c for c in CKS if any(k[2] == c for k in seeds)]
with open(os.path.join(EVAL, 'figure_data_primary.csv'), 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['algo', 'grid', 'ckpt', 'seed_index', 'remaining_dirt_pct', 'cleanliness_pct', 'depletions_per_episode', 'return'])
    for (a, g, c), v in sorted(seeds.items()):
        for i, x in enumerate(v): w.writerow([a, g, c, i, round(x[0], 4), round(100 - x[0], 4), round(x[1], 4), round(x[2], 2)])


def bars(metric, name, ylabel, title):
    k = METRIC[metric]
    fig, axes = plt.subplots(len(CKS), 5, figsize=(20, 3.1 * len(CKS)), squeeze=False)
    hi = {g: max([seeds[(a, g, c)][:, k].mean() + seeds[(a, g, c)][:, k].std() for a in ALGOS for c in present if (a, g, c) in seeds] or [1]) for g in GRIDS}
    lo = {g: min([seeds[(a, g, c)][:, k].mean() - seeds[(a, g, c)][:, k].std() for a in ALGOS for c in present if (a, g, c) in seeds] or [0]) for g in GRIDS}
    for i, c in enumerate(CKS):
        for j, g in enumerate(GRIDS):
            ax = axes[i, j]
            for n, a in enumerate(ALGOS):
                v = seeds.get((a, g, c))
                if v is None: continue
                ax.bar(n, v[:, k].mean(), 0.75, yerr=v[:, k].std(), color=COLORS[a], error_kw=dict(lw=.8, capsize=2, alpha=.7),
                       hatch='//' if a == 'dqn' else None, edgecolor='white' if a != 'dqn' else COLORS[a], lw=.4, label=LABEL(a))
            fmt = {'dirt': '{:.1f}', 'dep': '{:.2f}', 'ret': '{:.0f}'}[metric]
            for n, a in enumerate(ALGOS):
                v = seeds.get((a, g, c))
                if v is None: continue
                m = v[:, k].mean(); top = m + v[:, k].std() if m >= 0 else m - v[:, k].std()
                ax.annotate(fmt.format(m), (n, top), xytext=(0, 2 if m >= 0 else -2), textcoords='offset points', ha='center',
                            va='bottom' if m >= 0 else 'top', fontsize=6.5, rotation=90 if metric == 'ret' else 0, clip_on=False)
            ax.set_xticks([]); ax.grid(axis='y', alpha=.25); ax.set_xlim(-.6, 4.6)
            if metric == 'dirt': ax.set_ylim(0, 118)
            elif metric == 'dep': ax.set_ylim(0, hi[g] * 1.2)
            else: ax.set_ylim(min(lo[g] * 1.3, -1), max(hi[g] * 1.08, 1))
            if i == 0: ax.set_title(f'{g}x{g}')
            if j == 0: ax.set_ylabel(f'{c.upper()}\n{ylabel}')
    h = [plt.Rectangle((0, 0), 1, 1, color=COLORS[a], hatch='//' if a == 'dqn' else None) for a in ALGOS]
    fig.legend(h, [LABEL(a) for a in ALGOS], loc='lower center', ncol=5, frameon=False, fontsize=11)
    fig.suptitle(title); fig.tight_layout(rect=(0, .03, 1, .97)); fig.savefig(os.path.join(EVAL, name), dpi=120); plt.close(fig)


def lines(metric, name, ylabel, title):
    k = METRIC[metric]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7)); flat = list(axes.ravel()); X = np.array([int(c[:-1]) for c in present])
    for ax, g in zip(flat, GRIDS):
        for a in ALGOS:
            q = np.array([[np.percentile(seeds[(a, g, c)][:, k], p) for p in (50, 25, 75)] for c in present if (a, g, c) in seeds]).T
            if q.size == 0: continue
            ax.plot(X[:q.shape[1]], q[0], color=COLORS[a], lw=1.6, marker='o', ms=4, ls='--' if a == 'dqn' else '-')
            ax.fill_between(X[:q.shape[1]], q[1], q[2], color=COLORS[a], alpha=.13, lw=0)
        ax.set_xticks([10, 20, 30, 40]); ax.set_xticklabels(['10M', '20M', '30M', '40M']); ax.set_xlim(8, 42); ax.set_title(f'{g}x{g}', fontsize=10); ax.grid(alpha=.25)
        ax.set_xlabel('training checkpoint')
        if metric == 'dirt': ax.set_ylim(0, 105)
        elif metric == 'dep': ax.set_ylim(bottom=0)  # linear axes
    flat[0].set_ylabel(ylabel); flat[3].set_ylabel(ylabel); ax = flat[5]; ax.axis('off')
    for a in ALGOS: ax.plot([], [], color=COLORS[a], lw=2, marker='o', ls='--' if a == 'dqn' else '-', label=a.upper() + (' (argmax)' if a == 'dqn' else ' (sampling)'))
    ax.plot([], [], color='grey', alpha=.3, lw=8, label='25-75% (10 seeds)'); ax.legend(loc='center', frameon=False, fontsize=11)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(os.path.join(EVAL, name), dpi=130); plt.close(fig)


sub = '(mean ± std over 10 seeds; frozen policy, sampling, DQN argmax; 10 episodes, random initial battery)'
bars('dirt', 'bars_dirt_remaining.png', 'remaining dirt (%)', f'Remaining dirt per checkpoint {sub}')
bars('dep', 'bars_depletion.png', 'depletions per episode', f'Depletions per episode per checkpoint {sub}')
bars('ret', 'bars_return.png', 'episode return', f'Episode return per checkpoint {sub}')
lines('dirt', 'lines_dirtiness.png', 'dirtiness: remaining dirt (% of initial)', 'Dirtiness per training checkpoint, median and IQR')
lines('dep', 'lines_depletion.png', 'depletions per episode', 'Depletions per training checkpoint, median and IQR')
lines('ret', 'lines_return.png', 'episode return', 'Episode return per training checkpoint, median and IQR')
print('checkpoints:', present, '| groups:', len(seeds))
