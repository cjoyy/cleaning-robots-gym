import csv, hashlib, json, os, sys, time, zipfile
from types import ModuleType
from dataclasses import dataclass
from multiprocessing import Pool
REPO = r'<REPO>'
DL = REPO + '/tmp/kaggle_downloads'
OUT = REPO + '/tmp/eval_results'
ROWS = sys.argv[1]
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else 0
ONLY = sys.argv[3] if len(sys.argv) > 3 else ''
HEADER = 'from dataclasses import dataclass\nimport gymnasium as gym\nfrom gymnasium import spaces\nimport numpy as np\nimport torch\n\n'

def trusted_data():
    nb = json.load(open(REPO + '/experiments/kaggle/joy_benchmark/ppo.ipynb', encoding='utf-8'))
    for c in nb['cells']:
        s = ''.join(c['source'])
        if c['cell_type'] == 'code' and 'ENVIRONMENT_SOURCES = ' in s:
            ns = {}; exec(s, ns); return ns
    raise SystemExit('data cell not found')

G = {}
def init():
    import numpy as np, torch, gymnasium as gym
    from gymnasium import spaces
    torch.set_num_threads(1)
    G['d'] = trusted_data(); G['mods'] = {}
    G['np'], G['torch'], G['gym'], G['spaces'] = np, torch, gym, spaces

def env_module(key):
    if key not in G['mods']:
        m = ModuleType('env_' + key)
        m.__dict__.update(gym=G['gym'], spaces=G['spaces'], np=G['np'], torch=G['torch'], dataclass=dataclass,
                          OBSTACLES_BY_GRID=G['d']['OBSTACLES_BY_GRID'])
        exec(compile(G['d']['ENVIRONMENT_SOURCES'][key], 'env_' + key, 'exec'), m.__dict__)
        G['mods'][key] = m
    return G['mods'][key]

def snap_sha(key):
    src = G['d']['ENVIRONMENT_SOURCES'][key]
    return hashlib.sha256((HEADER + src.replace('OBSTACLES_BY_GRID', repr(G['d']['OBSTACLES_BY_GRID']))).encode()).hexdigest()

def work(job):
    path, label, fname = job
    t = time.time()
    try:
        from stable_baselines3 import A2C, DQN, PPO
        from sb3_contrib import TRPO
        d = os.path.join(DL, path)
        m = json.load(open(os.path.join(d, 'manifest.json')))
        key = m['benchmark_profile']['environment']
        shaok = snap_sha(key) == m['source_sha256']
        env = env_module(key); cfg = env.TaskConfig(**m['config'])
        cls = dict(PPO=PPO, A2C=A2C, DQN=DQN, TRPO=TRPO)[m['algorithm']]
        co = dict(learning_rate=0.0, lr_schedule=lambda _: 0.0, clip_range=lambda _: 0.2) if m['algorithm'] == 'PPO' else None
        model = cls.load(os.path.join(d, fname), device='cpu', custom_objects=co)
        metrics, rows = env.evaluate_model(model, cfg, [cfg.map_seed])
        r = rows[0]
        return dict(ok=True, path=path, algo=m['algorithm'], grid=m['grid'], seed=m['training_seed'], ckpt=label,
                    sha_match=shaok, secs=round(time.time() - t, 1), **{k: r[k] for k in r if k != 'seed'})
    except Exception as e:
        return dict(ok=False, path=path, ckpt=label, error=repr(e)[:200])

if __name__ == '__main__':
    rows = json.load(open(ROWS)); jobs = []
    for x in rows:
        if not (x['algo'] == 'ppo' and x['grid'] == 20): continue
        if ONLY and x['algo'] != ONLY: continue
        if x['grid'] == 7 and x['ts'] is None: continue
        if x['grid'] == 7 and x['acct'] == 'S07': continue
        d = os.path.join(DL, x['path'])
        if x['grid'] == 7: jobs.append((x['path'], 'last', 'last_model.zip'))
        else:
            for n in (10, 20, 30, 40): jobs.append((x['path'], f'{n}m', f'checkpoint_{n}m.zip'))
    jobs.sort(key=lambda j: -int(j[0].split('joy_benchmark/')[1].split('/')[1].split('x')[0]))
    if LIMIT: jobs = jobs[:LIMIT]
    os.makedirs(OUT, exist_ok=True)
    print(len(jobs), 'jobs', flush=True)
    f = open(OUT + '/eval_checkpoints' + ('_' + ONLY if ONLY else '') + '.csv', 'w', newline='', encoding='utf-8'); w = None; bad = []; n = 0
    with Pool(7, initializer=init) as p:
        for r in p.imap_unordered(work, jobs):
            n += 1
            if not r['ok']: bad.append(r); print('ERR', r, flush=True); continue
            r['source'] = r['path'].split('/')[0]; r['path'] = r['path'].split('joy_benchmark/')[1]
            if w is None: w = csv.DictWriter(f, fieldnames=list(r)); w.writeheader()
            w.writerow(r); f.flush()
            if n % 25 == 0: print(n, 'done', time.strftime('%T'), flush=True)
    print('DONE', n, 'errors', len(bad), flush=True)
