import json, os, sys, collections
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
REPO = '<REPO>'
DL = REPO + '/tmp/kaggle_downloads'; OUT = REPO + '/tmp/learning_curves'; os.makedirs(OUT, exist_ok=True)
rows = json.load(open(sys.argv[1])) + json.load(open(os.path.dirname(os.path.abspath(__file__)) + '/rows_ppo20.json'))
COL = {'PPO': '#257de0', 'TRPO': '#f47230', 'DQN': '#00b894', 'A2C': '#f2a600'}
W = 50
runs = collections.defaultdict(list)
for x in rows:
    if x['algo'] == 'ppo' and x['grid'] == 20 and 'ppo-cleaner-20x20/v' not in x['path']: continue
    if x['grid'] == 7 and (x['ts'] is None or x['acct'] == 'S07'): continue
    if x['algo'] == 'ppo' and x['grid'] == 25 and x['acct'] == 'S10': continue
    if x['path'] not in runs[(x['grid'], x['algo'].upper())]: runs[(x['grid'], x['algo'].upper())].append(x['path'])
def curve(path, xs):
    a = np.genfromtxt(os.path.join(DL, path, 'learning_curve.csv'), delimiter=',', skip_header=1, usecols=(0, 3))
    a = a[np.argsort(a[:, 0], kind='stable')]
    r = np.convolve(a[:, 1], np.ones(W) / W, mode='valid'); t = a[W - 1:, 0]
    return np.interp(xs, t, r, left=np.nan, right=np.nan)
plt.rcParams.update({'font.size': 11, 'axes.facecolor': '#ffffff', 'axes.edgecolor': '#cccccc', 'axes.labelcolor': '#191919',
                     'xtick.color': '#666666', 'ytick.color': '#666666', 'text.color': '#191919'})
data = {}
for g in (7, 14, 20, 25, 40, 50):
    budget = 10e6 if g == 7 else 40e6; xs = np.linspace(0, budget, 400)
    data[g] = {}
    for al in ('PPO', 'TRPO', 'DQN', 'A2C'):
        ps = runs.get((g, al), [])
        if not ps: continue
        c = np.array([curve(p, xs) for p in ps]); data[g][al] = (xs, np.nanmean(c, 0), np.nanstd(c, 0), len(ps))
def draw(ax, g):
    for al, (xs, m, s, n) in data[g].items():
        ax.fill_between(xs / 1e6, m - s, m + s, color=COL[al], alpha=.18, lw=0)
        ax.plot(xs / 1e6, m, color=COL[al], lw=2, label=f'{al} (n={n})')
    ax.set_xlabel('Timesteps (juta)'); ax.set_ylabel('Training reward\n(rata-rata bergerak 50 episode)')
    ax.set_title(f'Grid {g}×{g}', loc='left', fontweight='bold')
    ax.grid(axis='y', color='#eeeeee', lw=1); ax.set_axisbelow(True)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    ax.set_xlim(0, (10 if g == 7 else 40)); ax.legend(frameon=False, loc='lower right', fontsize=10)
for g in data:
    f, ax = plt.subplots(figsize=(8, 5), dpi=150); draw(ax, g)
    f.text(.01, .01, 'Garis = rata-rata 10 seed; area = ±1 standar deviasi antar seed', fontsize=8, color='#666666')
    f.tight_layout(rect=(0, .03, 1, 1)); f.savefig(f'{OUT}/learning_curve_{g}x{g}.png'); plt.close(f)
f, axs = plt.subplots(2, 3, figsize=(18, 10), dpi=110)
for ax, g in zip(axs.flat, data): draw(ax, g)
f.text(.01, .005, 'Garis = rata-rata 10 seed; area = ±1 standar deviasi antar seed. ', fontsize=10, color='#666666')
f.tight_layout(rect=(0, .02, 1, 1)); f.savefig(f'{OUT}/learning_curve_semua_grid.png'); print('ok', os.listdir(OUT))
