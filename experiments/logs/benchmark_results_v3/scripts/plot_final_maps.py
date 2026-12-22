"""Final-state maps for one grid: columns = algorithm, rows = checkpoint (10M-40M).
Each panel = the best seed (lowest remaining dirt in episode 0 of eval_primary.csv, ties -> fewer depletions -> lower seed id),
re-run for episode 0 (reset seed map_seed+0, random initial battery), frozen policy, sampling (DQN argmax), full horizon.
Usage: .venv\\Scripts\\python.exe experiments/logs/benchmark_results_v3/scripts/plot_final_maps.py 14"""
import csv, os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate_checkpoints import RUNS, make_env, load_policy

EVAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'eval')
ALGOS = ['ppo', 'trpo', 'a2c', 'dqn', 'sac']; CKS = ['10m', '20m', '30m', '40m']
DIRT = {0: '#ffffff', 1: '#f2d9a6', 2: '#d99a5b', 3: '#8b4a1f'}
grid = int(sys.argv[1]) if len(sys.argv) > 1 else 14

best = {}
for r in csv.DictReader(open(os.path.join(EVAL, 'eval_primary.csv'))):
    if int(r['grid']) != grid or r['episode'] != '0': continue
    key = (r['algo'], r['ckpt']); val = (float(r['final_dirt']), float(r['depletions']), int(r['seed']))
    if key not in best or val < best[key]: best[key] = val


def run(algo, ck, seed):
    import torch
    torch.set_num_threads(1)
    run_dir = os.path.join(RUNS, algo.upper(), f'{grid}x{grid}', f'seed_{seed}')
    act = load_policy(algo, os.path.join(run_dir, f'checkpoint_{ck}' + ('.pt' if algo == 'sac' else '.zip')))
    env, task = make_env(run_dir, False)
    obs, _ = env.reset(seed=task['map_seed']); init = float(sum(env.dirt.values()))
    torch.manual_seed(7000); dep = steps = 0; done = False
    while not done:
        obs, r, te, tr, info = env.step(act(obs, algo == 'dqn')); done = te or tr; steps += 1; dep += int(info['battery_depleted'])
    return env, init, steps, dep


K = grid / 14; F = K ** 0.6  # panel size grows linearly with the grid, text/marker size more slowly
fig, axes = plt.subplots(len(CKS), len(ALGOS), figsize=(6.2 * K * len(ALGOS), 7.4 * K * len(CKS)))
for i, ck in enumerate(CKS):
    for j, al in enumerate(ALGOS):
        ax = axes[i, j]; seed = best[(al, ck)][2]
        env, init, steps, dep = run(al, ck, seed); left = float(sum(env.dirt.values()))
        assert abs(left - best[(al, ck)][0]) < 1e-6, (al, ck, left, best[(al, ck)])  # reproduces the evaluated episode
        for r in range(1, env.rows + 1):
            for c in range(1, env.cols + 1):
                p = (r, c)
                color = '#434950' if p in env.obstacles else '#3ea66b' if p == env.dock else DIRT[int(round(env.dirt[p]))]
                ax.add_patch(Rectangle((c - 1, env.rows - r), 1, 1, facecolor=color, edgecolor='#c9ced3', lw=.6))
        ax.text(0.5, env.rows - .5, 'D', ha='center', va='center', fontsize=14 * F, color='white', weight='bold')
        ax.plot(env.pos[1] - .5, env.rows - env.pos[0] + .5, 'o', color='#1f6fe0', ms=13 * F)
        ax.set_xlim(0, env.cols); ax.set_ylim(0, env.rows); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
        name = al.upper() + (' (argmax)' if al == 'dqn' else '')
        ax.set_title(f'{name} | seed {seed}\nremaining {left:.0f}/{init:.0f} ({100 * left / init:.1f}%) | depl {dep}', fontsize=15 * F, pad=10 * F)
        if j == 0: ax.set_ylabel(f'{ck.upper()} timesteps', fontsize=18 * F)
        print(al, ck, 'seed', seed, f'remaining {left:.0f}/{init:.0f}', flush=True)
h = [Rectangle((0, 0), 1, 1, facecolor=DIRT[0], edgecolor='grey'), Rectangle((0, 0), 1, 1, color=DIRT[1]), Rectangle((0, 0), 1, 1, color=DIRT[2]),
     Rectangle((0, 0), 1, 1, color=DIRT[3]), Rectangle((0, 0), 1, 1, color='#434950'), Rectangle((0, 0), 1, 1, color='#3ea66b'), plt.Line2D([], [], marker='o', color='#1f6fe0', ls='')]
fig.legend(h, ['clean', 'dirt 1', 'dirt 2', 'dirt 3', 'obstacle', 'dock', 'robot (final position)'], loc='lower center', ncol=7, frameon=False, fontsize=16 * F)
fig.suptitle(f'Grid {grid}x{grid} at the final timestep (step {steps:,}, map_seed 2026, frozen policy: sampling, DQN argmax; best seed of 10 per panel; random initial battery)', fontweight='bold', fontsize=20 * F)
fig.tight_layout(rect=(0, .03, 1, .97), h_pad=4 * F, w_pad=3 * F); out = os.path.join(EVAL, f'final_maps_{grid}x{grid}.png'); fig.savefig(out, dpi=max(40, 80 / K ** 0.5)); print('saved', out)
