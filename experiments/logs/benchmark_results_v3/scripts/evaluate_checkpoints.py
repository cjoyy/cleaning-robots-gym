"""Evaluate Joy-benchmark v3 weights (7 actions incl. Stay; PPO, TRPO, A2C, DQN, SAC; static 14-50).

Run from the repo root, with the project's virtual environment:
    .venv\\Scripts\\python.exe experiments/logs/benchmark_results_v3/scripts/evaluate_checkpoints.py \
        --algo ppo trpo a2c dqn sac --grid 14 20 25 40 50 --seeds 0-9 --ckpt 40m \
        --mode sample argmax --episodes 10 --workers 7 --out eval_40m.csv

The environment and the task configuration come from each run's own source_snapshot.py and manifest.json
(identical to training). Episode k resets with seed map_seed+k, which draws the initial battery uniformly
in [0, 100] (same draws for every model). Argmax is deterministic given the battery draw. DQN has no
stochastic policy, so it is evaluated with argmax only. One extra argmax episode starts with a full battery.
"""
import argparse, csv, importlib.util, json, os, sys, time
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, '..', 'runs')
FIELDS = ['algo', 'grid', 'seed', 'ckpt', 'mode', 'battery', 'episode', 'steps', 'initial_dirt', 'final_dirt',
          'cleanliness_pct', 'remaining_pct', 'depletions', 'battery_out_events', 'stay_frac', 'charge_frac', 'clean_frac', 'return']
_MODULES = {}


def env_module(path):
    if path not in _MODULES:
        spec = importlib.util.spec_from_file_location('env_' + str(len(_MODULES)), path)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        _MODULES[path] = module
    return _MODULES[path]


def make_env(run_dir, full_battery):
    manifest = json.load(open(os.path.join(run_dir, 'manifest.json'), encoding='utf-8'))
    module = env_module(os.path.join(run_dir, 'source_snapshot.py'))
    task = dict(manifest['config'])
    if full_battery:
        task['initial_battery'] = [task['capacity']] * 2
    return module.StandaloneCleaningRobotEnv(module.TaskConfig(**task)), task


def load_policy(algo, path):
    import torch
    if algo == 'sac':
        state = torch.load(path, map_location='cpu', weights_only=False)
        width = next(iter(state['actor'].values())).shape[1]
        count = list(state['actor'].values())[-1].shape[0]
        net = torch.nn.Sequential(torch.nn.Linear(width, 128), torch.nn.Tanh(), torch.nn.Linear(128, 128),
                                  torch.nn.Tanh(), torch.nn.Linear(128, count))
        net.load_state_dict(state['actor']); net.eval()

        def act(obs, deterministic):
            with torch.no_grad():
                logits = net(torch.as_tensor(obs, dtype=torch.float32))
                return int(logits.argmax(-1) if deterministic else torch.distributions.Categorical(logits=logits).sample())
        return act
    from stable_baselines3 import A2C, DQN, PPO
    from sb3_contrib import TRPO
    co = dict(learning_rate=0.0, lr_schedule=lambda _: 0.0, clip_range=lambda _: 0.2, exploration_schedule=lambda _: 0.0)
    model = {'ppo': PPO, 'trpo': TRPO, 'a2c': A2C, 'dqn': DQN}[algo].load(path, device='cpu', custom_objects=co)
    return lambda obs, deterministic: int(model.predict(obs[None], deterministic=deterministic)[0][0])


def work(job):
    algo, grid, seed, ck, modes, episodes, base_seed, full = job
    import torch
    torch.set_num_threads(1)
    run_dir = os.path.join(RUNS, algo.upper(), f'{grid}x{grid}', f'seed_{seed}')
    ext = '.pt' if algo == 'sac' else '.zip'
    act = load_policy(algo, os.path.join(run_dir, f'checkpoint_{ck}{ext}'))
    rows = []
    plan = []
    for mode in modes:
        if algo == 'dqn' and mode == 'sample':
            continue
        n = episodes
        plan += [(mode, 'random', k) for k in range(n)]
        if mode == 'argmax' and full:
            plan.append((mode, 'full', 0))
    for mode, battery, k in plan:
        env, task = make_env(run_dir, battery == 'full')
        obs, _ = env.reset(seed=task['map_seed'] + k)
        init = float(sum(env.dirt.values())); start = env.battery
        torch.manual_seed(base_seed + k)
        det = mode == 'argmax'; counts = np.zeros(7); dep = ev = steps = 0; done = False; ret = 0.0
        while not done:
            a = act(obs, det); b0 = env.battery
            obs, r, te, tr, info = env.step(a); done = te or tr; steps += 1; counts[a] += 1; ret += float(r)  # raw env reward
            if info['battery_depleted']:
                dep += 1; ev += int(b0 > 0)
        left = float(sum(env.dirt.values()))
        rows.append([algo, grid, seed, ck, mode, battery, k, steps, init, left, 100 * (1 - left / init),
                     100 * left / init, dep, ev, counts[6] / steps, counts[5] / steps, counts[4] / steps, ret])
    return rows


def parse_seeds(s):
    a, _, b = s.partition('-'); return list(range(int(a), int(b or a) + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--algo', nargs='+', default=['ppo', 'trpo', 'a2c', 'dqn', 'sac'], choices=['ppo', 'trpo', 'a2c', 'dqn', 'sac'])
    ap.add_argument('--grid', nargs='+', type=int, default=[14, 20, 25, 40, 50])
    ap.add_argument('--seeds', default='0-9')
    ap.add_argument('--ckpt', nargs='+', default=['40m'], choices=['10m', '20m', '30m', '40m'])
    ap.add_argument('--mode', nargs='+', default=['sample', 'argmax'], choices=['sample', 'argmax'])
    ap.add_argument('--episodes', type=int, default=10)
    ap.add_argument('--base-seed', type=int, default=7000)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--primary', action='store_true', help='sampling for PPO/TRPO/A2C/SAC, argmax for DQN only; no full-battery episode')
    ap.add_argument('--out', default='eval_hasil.csv')
    a = ap.parse_args()
    jobs = [(al, g, s, c, (['argmax'] if al == 'dqn' else ['sample']) if a.primary else a.mode, a.episodes, a.base_seed, not a.primary) for g in sorted(a.grid, reverse=True) for al in a.algo
            for s in parse_seeds(a.seeds) for c in a.ckpt]
    def exists(j):
        d = os.path.join(RUNS, j[0].upper(), f'{j[1]}x{j[1]}', f'seed_{j[2]}')
        return os.path.exists(os.path.join(d, f'checkpoint_{j[3]}' + ('.pt' if j[0] == 'sac' else '.zip')))
    jobs = [j for j in jobs if exists(j)]
    # Resumable: every finished model is appended to <out>.partial.jsonl; a rerun skips models already there.
    partial = a.out + '.partial.jsonl'; rows = []; done = set()
    if os.path.exists(partial):
        for line in open(partial, encoding='utf-8'):
            r = json.loads(line); rows += r; done.add((r[0][0], r[0][1], r[0][2], r[0][3]))
    jobs = [j for j in jobs if (j[0], j[1], j[2], j[3]) not in done]
    print(f'{len(jobs)} models to evaluate ({len(done)} already done), {a.workers} processes', flush=True)
    t0 = time.time()
    with Pool(a.workers) as p, open(partial, 'a', encoding='utf-8') as pf:
        for i, r in enumerate(p.imap_unordered(work, jobs), 1):
            rows += r; pf.write(json.dumps(r) + '\n'); pf.flush()
            print(f'[{i}/{len(jobs)}] {r[0][0]} {r[0][1]}x{r[0][1]} seed {r[0][2]} {r[0][3]} ({time.time() - t0:.0f}s)', flush=True)
    rows.sort(key=lambda x: (x[0], x[1], x[2], x[3], x[4], x[5], x[6]))
    with open(a.out, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(FIELDS); w.writerows(rows)
    per = {}
    for r in rows: per.setdefault((r[0], r[1], r[2], r[3], r[4], r[5]), []).append(r)
    summ = {}
    for k, v in per.items():
        summ.setdefault((k[0], k[1], k[3], k[4], k[5]), []).append((np.mean([x[10] for x in v]), np.mean([x[12] for x in v]), np.mean([x[14] for x in v]), np.mean([x[17] for x in v])))
    out2 = os.path.splitext(a.out)[0] + '_summary.csv'
    with open(out2, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['algo', 'grid', 'ckpt', 'mode', 'battery', 'n_seed', 'cleanliness_mean_pct', 'cleanliness_std_between_seeds', 'cleanliness_min', 'cleanliness_max', 'depletions_per_episode', 'stay_frac', 'return_mean'])
        for k in sorted(summ):
            v = np.array(summ[k]); w.writerow([*k, len(v), f'{v[:, 0].mean():.2f}', f'{v[:, 0].std():.2f}', f'{v[:, 0].min():.2f}', f'{v[:, 0].max():.2f}', f'{v[:, 1].mean():.3f}', f'{v[:, 2].mean():.4f}', f'{v[:, 3].mean():.1f}'])
    print(f'done: {a.out} and {out2}')


if __name__ == '__main__':
    main()
