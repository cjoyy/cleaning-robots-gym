"""Evaluasi bobot PPO/TRPO benchmark v2 (static 14x14 sampai 50x50).

Jalankan dari ROOT repo:
    python experiments/logs/benchmark_results_v2/scripts/evaluate_checkpoints.py \
        --algo ppo trpo --grid 14 20 25 40 50 --seeds 0-9 --ckpt 10m 20m 30m 40m \
        --mode sample argmax --episodes 20 --workers 4 --out eval_hasil.csv

Environment dan konfigurasi dibaca dari experiments/kaggle/joy_benchmark/ppo.ipynb
(sama persis dengan yang dipakai saat training). Baterai awal evaluasi = 100, peta tetap map_seed 2026.
"""
import argparse, csv, json, os, sys, time
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
NOTEBOOK = os.path.join(REPO, 'experiments', 'kaggle', 'joy_benchmark', 'ppo.ipynb')
RUNS = os.path.join(HERE, '..', 'runs')
FIELDS = ['algo', 'grid', 'seed', 'ckpt', 'mode', 'episode', 'steps', 'initial_dirt', 'final_dirt',
          'cleanliness_pct', 'remaining_pct', 'depletions', 'battery_out_events']


def load_ns():
    nb = json.load(open(NOTEBOOK, encoding='utf-8')); ns = {}
    for c in nb['cells']:
        s = ''.join(c['source'])
        if c['cell_type'] == 'code' and 'ENVIRONMENT_SOURCES = ' in s:
            exec(s, ns)
    return ns


def make_env(grid):
    import gymnasium as gym, torch
    from gymnasium import spaces
    from types import ModuleType
    from dataclasses import dataclass
    ns = load_ns(); p = ns['PROFILES'][f'{grid}:static']; m = ModuleType('env')
    m.__dict__.update(gym=gym, spaces=spaces, np=np, torch=torch, dataclass=dataclass, OBSTACLES_BY_GRID=ns['OBSTACLES_BY_GRID'])
    exec(compile(ns['ENVIRONMENT_SOURCES'][p['environment']], 'env', 'exec'), m.__dict__)
    return m.StandaloneCleaningRobotEnv(m.TaskConfig(**p['task']))


def work(job):
    algo, grid, seed, ck, modes, episodes, base_seed = job
    import torch
    from stable_baselines3 import PPO
    from sb3_contrib import TRPO
    torch.set_num_threads(1)
    path = os.path.join(RUNS, algo.upper(), f'{grid}x{grid}', f'seed_{seed}', f'checkpoint_{ck}.zip')
    # custom_objects: jadwal learning rate tidak bisa di-unpickle lintas versi Python; tidak mempengaruhi inferensi.
    co = dict(learning_rate=0.0, lr_schedule=lambda _: 0.0, clip_range=lambda _: 0.2) if algo == 'ppo' else None
    model = {'ppo': PPO, 'trpo': TRPO}[algo].load(path, device='cpu', custom_objects=co)
    rows = []
    for mode in modes:
        det = mode == 'argmax'
        for ep in range(1 if det else episodes):
            env = make_env(grid); obs, _ = env.reset(seed=2026); init = float(sum(env.dirt.values()))
            torch.manual_seed(base_seed + ep); dep = ev = steps = 0; done = False
            while not done:
                a, _ = model.predict(obs[None], deterministic=det); b0 = env.battery
                obs, r, te, tr, info = env.step(int(a[0])); done = te or tr; steps += 1
                if info['battery_depleted']:
                    dep += 1; ev += int(b0 > 0)
            left = float(sum(env.dirt.values()))
            rows.append([algo, grid, seed, ck, mode, ep, steps, init, left, 100 * (1 - left / init), 100 * left / init, dep, ev])
    return rows


def parse_seeds(s):
    a, _, b = s.partition('-'); return list(range(int(a), int(b or a) + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--algo', nargs='+', default=['ppo', 'trpo'], choices=['ppo', 'trpo'])
    ap.add_argument('--grid', nargs='+', type=int, default=[14, 20, 25, 40, 50])
    ap.add_argument('--seeds', default='0-9')
    ap.add_argument('--ckpt', nargs='+', default=['40m'], choices=['10m', '20m', '30m', '40m'])
    ap.add_argument('--mode', nargs='+', default=['sample', 'argmax'], choices=['sample', 'argmax'])
    ap.add_argument('--episodes', type=int, default=20, help='jumlah episode untuk mode sample (argmax selalu 1)')
    ap.add_argument('--base-seed', type=int, default=7000, help='seed torch untuk undian aksi (episode ke-k memakai base+k)')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument('--out', default='eval_hasil.csv')
    a = ap.parse_args()
    jobs = [(al, g, s, c, a.mode, a.episodes, a.base_seed) for g in sorted(a.grid, reverse=True) for al in a.algo
            for s in parse_seeds(a.seeds) for c in a.ckpt]
    jobs = [j for j in jobs if os.path.exists(os.path.join(RUNS, j[0].upper(), f'{j[1]}x{j[1]}', f'seed_{j[2]}', f'checkpoint_{j[3]}.zip'))]
    print(f'{len(jobs)} model dievaluasi dengan {a.workers} proses', flush=True)
    rows = []; t0 = time.time()
    with Pool(a.workers) as p:
        for i, r in enumerate(p.imap_unordered(work, jobs), 1):
            rows += r; print(f'[{i}/{len(jobs)}] {r[0][0]} {r[0][1]}x{r[0][1]} seed {r[0][2]} {r[0][3]}  ({time.time() - t0:.0f} dtk)', flush=True)
    rows.sort(key=lambda x: (x[0], x[1], x[2], x[3], x[4], x[5]))
    with open(a.out, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(FIELDS); w.writerows(rows)
    # ringkasan: rata-rata per seed dulu, lalu rata-rata dan std antar seed
    per = {}
    for r in rows: per.setdefault(tuple(r[:5]), []).append(r)
    summ = {}
    for k, v in per.items():
        summ.setdefault((k[0], k[1], k[3], k[4]), []).append((np.mean([x[9] for x in v]), sum(x[11] for x in v) / len(v), sum(x[12] for x in v) / len(v)))
    out2 = os.path.splitext(a.out)[0] + '_ringkasan.csv'
    with open(out2, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['algo', 'grid', 'ckpt', 'mode', 'n_seed', 'kebersihan_rata2_pct', 'kebersihan_std_antar_seed', 'kebersihan_min', 'kebersihan_maks', 'total_depletion_semua_seed', 'total_battery_out_semua_seed'])
        for k in sorted(summ):
            v = np.array(summ[k]); w.writerow([*k, len(v), f'{v[:, 0].mean():.2f}', f'{v[:, 0].std():.2f}', f'{v[:, 0].min():.2f}', f'{v[:, 0].max():.2f}', f'{v[:, 1].sum():.1f}', f'{v[:, 2].sum():.1f}'])
    print(f'selesai: {a.out} dan {out2}')


if __name__ == '__main__':
    main()
