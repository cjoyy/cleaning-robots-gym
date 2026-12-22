"""Learning curves (mean +/- 1 std over 10 seeds) from each run's policy_eval.csv (argmax, periodic evaluation)."""
import csv, os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); RUNS = os.path.join(HERE, '..', 'runs'); OUT = os.path.join(HERE, '..', 'eval')
ALGOS = ['PPO', 'TRPO', 'A2C', 'DQN', 'SAC']; GRIDS = [14, 20, 25, 40, 50]
COLORS = dict(PPO='#0072B2', TRPO='#D55E00', A2C='#009E73', DQN='#CC79A7', SAC='#E69F00')  # Okabe-Ito


def load(algo, grid, seed):
    d = {}
    for r in csv.DictReader(open(os.path.join(RUNS, algo, f'{grid}x{grid}', f'seed_{seed}', 'policy_eval.csv'))):
        d[round(float(r['timesteps']) / 1e6)] = (float(r['remaining_dirt']), float(r['depletions']))  # duplicates: keep last
    return d


data, init = {}, {}
for g in GRIDS:
    init[g] = float(next(csv.DictReader(open(os.path.join(RUNS, 'PPO', f'{g}x{g}', 'seed_0', 'final_argmax_eval.csv'))))['initial_dirt'])
    for a in ALGOS:
        runs = [load(a, g, s) for s in range(10)]
        xs = sorted(set.intersection(*[set(r) for r in runs]))
        data[(a, g)] = (np.array(xs), np.array([[r[x][0] for x in xs] for r in runs]) / init[g] * 100, np.array([[r[x][1] for x in xs] for r in runs]))


def panel(ax, g, what):
    for a in ALGOS:
        x, dirt, dep = data[(a, g)]; y = dirt if what == 'dirt' else dep
        m, s = y.mean(0), y.std(0)
        ax.plot(x, m, color=COLORS[a], lw=1.6, label=a); ax.fill_between(x, m - s, m + s, color=COLORS[a], alpha=.12, lw=0)
    ax.set_xlim(0, 40); ax.grid(alpha=.25); ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_ylim(0, 105) if what == 'dirt' else ax.set_ylim(bottom=0)


fig, axes = plt.subplots(2, 5, figsize=(20, 7), sharex=True)
for j, g in enumerate(GRIDS):
    panel(axes[0, j], g, 'dirt'); panel(axes[1, j], g, 'dep'); axes[0, j].set_title(f'{g}x{g}'); axes[1, j].set_xlabel('timesteps (millions)')
axes[0, 0].set_ylabel('remaining dirt (% of initial)'); axes[1, 0].set_ylabel('depletions per episode')
axes[0, 0].legend(ncol=1, fontsize=9, frameon=False)
fig.suptitle('Learning curves, static 14-50 with Stay (mean ± 1 std over 10 seeds; argmax policy, periodic evaluation)')
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'learning_curve_all_grids.png'), dpi=130); plt.close(fig)
for g in GRIDS:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4)); panel(ax[0], g, 'dirt'); panel(ax[1], g, 'dep')
    ax[0].set_ylabel('remaining dirt (% of initial)'); ax[1].set_ylabel('depletions per episode')
    for a_ in ax: a_.set_xlabel('timesteps (millions)')
    ax[0].legend(frameon=False, fontsize=9); fig.suptitle(f'{g}x{g}: learning curves (mean ± 1 std, 10 seeds)')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f'learning_curve_{g}x{g}.png'), dpi=130); plt.close(fig)
print('ok')
