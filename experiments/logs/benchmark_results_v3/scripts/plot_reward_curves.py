"""Reward learning curves (mean +/- 1 std over 10 seeds). Top: training episode return (per 1M-step bin,
from learning_curve.csv). Bottom: periodic argmax evaluation return (policy_eval.csv). Raw returns (not x0.01)."""
import csv, os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); RUNS = os.path.join(HERE, '..', 'runs'); OUT = os.path.join(HERE, '..', 'eval')
ALGOS = ['PPO', 'TRPO', 'A2C', 'DQN', 'SAC']; GRIDS = [14, 20, 25, 40, 50]
COLORS = dict(PPO='#0072B2', TRPO='#D55E00', A2C='#009E73', DQN='#CC79A7', SAC='#E69F00')
BINS = np.arange(0, 41)


def train_curve(algo, grid, seed):
    sums, cnt = np.zeros(41), np.zeros(41)
    for r in csv.DictReader(open(os.path.join(RUNS, algo, f'{grid}x{grid}', f'seed_{seed}', 'learning_curve.csv'))):
        b = min(int(float(r['timesteps']) // 1e6), 40); sums[b] += float(r['total_reward']); cnt[b] += 1
    out = np.where(cnt > 0, sums / np.maximum(cnt, 1), np.nan)
    return out


def eval_curve(algo, grid, seed):
    d = {}
    for r in csv.DictReader(open(os.path.join(RUNS, algo, f'{grid}x{grid}', f'seed_{seed}', 'policy_eval.csv'))):
        d[round(float(r['timesteps']) / 1e6)] = float(r['total_reward'])
    return np.array([d.get(b, np.nan) for b in BINS])


data = {(a, g): (np.array([train_curve(a, g, s) for s in range(10)]), np.array([eval_curve(a, g, s) for s in range(10)])) for a in ALGOS for g in GRIDS}


def panel(ax, g, k):
    for a in ALGOS:
        y = data[(a, g)][k]; m, s = np.nanmean(y, 0), np.nanstd(y, 0)
        ax.plot(BINS, m, color=COLORS[a], lw=1.6, label=a); ax.fill_between(BINS, m - s, m + s, color=COLORS[a], alpha=.12, lw=0)
    ax.set_xlim(0, 40); ax.set_xticks([0, 10, 20, 30, 40]); ax.grid(alpha=.25)


fig, axes = plt.subplots(2, 5, figsize=(20, 7), sharex=True)
for j, g in enumerate(GRIDS):
    panel(axes[0, j], g, 0); panel(axes[1, j], g, 1); axes[0, j].set_title(f'{g}x{g}'); axes[1, j].set_xlabel('timesteps (millions)')
axes[0, 0].set_ylabel('training episode return'); axes[1, 0].set_ylabel('evaluation return (argmax)')
axes[0, 0].legend(frameon=False, fontsize=9)
fig.suptitle('Reward learning curves, static 14-50 with Stay (mean ± 1 std over 10 seeds)')
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'reward_curve_all_grids.png'), dpi=130); plt.close(fig)
for g in GRIDS:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4)); panel(ax[0], g, 0); panel(ax[1], g, 1)
    ax[0].set_ylabel('training episode return'); ax[1].set_ylabel('evaluation return (argmax)')
    for a_ in ax: a_.set_xlabel('timesteps (millions)')
    ax[0].legend(frameon=False, fontsize=9); fig.suptitle(f'{g}x{g}: reward learning curves (mean ± 1 std, 10 seeds)')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f'reward_curve_{g}x{g}.png'), dpi=130); plt.close(fig)
fig, axes = plt.subplots(1, 5, figsize=(24, 5.2))  # training return only, one row
for j, g in enumerate(GRIDS):
    panel(axes[j], g, 0); axes[j].set_title(f'{g}x{g}', fontsize=14); axes[j].set_xlabel('timesteps (millions)', fontsize=12)
axes[0].set_ylabel('training episode return', fontsize=12); axes[0].legend(frameon=False, fontsize=11)
fig.suptitle('Training reward learning curves, static 14-50 with Stay (mean ± 1 std over 10 seeds)', fontsize=15)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'reward_curve_training_all_grids.png'), dpi=130); plt.close(fig)
print('ok')
