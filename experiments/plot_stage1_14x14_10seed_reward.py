"""Plot total episode reward for the ten 14x14 Stage 1 baseline seeds."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / 'logs/kaggle/stage1_14x14_final7_numpy_10seed'
OUT = ROOT / 'reports/stage1_14x14_final7_numpy_10seed/learning_curve_10seed.png'

grid = np.arange(.5, 40.01, .5)
curves = []
for seed in range(10):
    path = next((LOGS / f'seed{seed}').rglob('learning_curve.csv'))
    with path.open(encoding='utf-8', newline='') as file:
        rows = list(csv.DictReader(file))
    steps = np.array([int(row['timesteps']) for row in rows]) / 1e6
    rewards = np.array([float(row['mean_reward']) for row in rows])
    idx = np.searchsorted(steps, grid, side='right') - 1
    if np.any(idx < 0):
        raise RuntimeError(f'Incomplete learning curve for seed {seed}')
    curves.append(rewards[idx])
curves = np.stack(curves)

fig, (full, zoom) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                 gridspec_kw={'height_ratios': [1, 1]},
                                 constrained_layout=True)
colors = plt.get_cmap('tab10').colors
for ax in (full, zoom):
    for seed, curve in enumerate(curves):
        ax.plot(grid, curve, color=colors[seed], alpha=.48, lw=1,
                label=f'Seed {seed}' if ax is full else None)
    ax.plot(grid, curves.mean(axis=0), color='#111827', lw=2.4,
            label='Mean across seeds' if ax is full else None)
    ax.grid(alpha=.25)
    ax.set_ylabel('Mean episode total reward\n(last 100 episodes)')
full.set_title('14×14 static Stage 1 — 10 training seeds (entropy 0.03 → 0.003)')
full.set_ylim(-16500, 500)
zoom.set_ylim(-1000, 100)
zoom.set_xlabel('Training timesteps (millions)')
zoom.text(.01, .96, 'Zoom: late training', transform=zoom.transAxes,
          va='top', fontsize=9, color='#374151')
full.legend(ncol=6, loc='lower right', fontsize=8, framealpha=.9)
fig.savefig(OUT, dpi=180)
plt.close(fig)
print(OUT)
