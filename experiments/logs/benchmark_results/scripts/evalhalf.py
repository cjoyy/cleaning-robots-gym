import csv, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = [sys.argv[0], sys.argv[1]]
import evalall as E
from multiprocessing import Pool
def work(job):
    path, label, fname = job
    try:
        from stable_baselines3 import A2C, DQN, PPO
        from sb3_contrib import TRPO
        d = os.path.join(E.DL, path); m = json.load(open(os.path.join(d, 'manifest.json')))
        env = E.env_module(m['benchmark_profile']['environment'])
        hz = int(m['config']['max_steps']) // 2
        cfg = env.TaskConfig(**{**m['config'], 'max_steps': hz})
        cls = dict(PPO=PPO, TRPO=TRPO, DQN=DQN, A2C=A2C)[m['algorithm']]
        co = dict(learning_rate=0.0, lr_schedule=lambda _: 0.0, clip_range=lambda _: 0.2) if m['algorithm'] == 'PPO' else None
        model = cls.load(os.path.join(d, fname), device='cpu', custom_objects=co)
        _, rows = env.evaluate_model(model, cfg, [cfg.map_seed]); r = rows[0]
        return dict(ok=True, algo=m['algorithm'], grid=m['grid'], seed=m['training_seed'], ckpt=label, horizon=hz,
                    **{k: r[k] for k in ('initial_dirt', 'final_dirt', 'success', 'steps', 'depletions', 'last_clean_step', 'Clean')},
                    source=path.split('/')[0])
    except Exception as e:
        return dict(ok=False, path=path, error=repr(e)[:200])
if __name__ == '__main__':
    rows = json.load(open(sys.argv[1])) + json.load(open(os.path.dirname(os.path.abspath(__file__)) + '/rows_ppo20.json')); jobs = []
    for x in rows:
        if x['algo'] == 'ppo' and x['grid'] == 20 and x['acct'] == 'S09' and 'ppo-cleaner-20x20/v' not in x['path']: continue
        if x['grid'] == 7 and (x['ts'] is None or x['acct'] == 'S07'): continue
        if x['algo'] == 'ppo' and x['grid'] == 25 and x['acct'] == 'S10': continue
        if x['grid'] == 7: jobs.append((x['path'], 'last', 'last_model.zip'))
        else: jobs += [(x['path'], f'{n}m', f'checkpoint_{n}m.zip') for n in (10, 20, 30, 40)]
    jobs.sort(key=lambda j: -int(j[0].split('joy_benchmark/')[1].split('/')[1].split('x')[0]))
    jobs = list(dict.fromkeys(jobs))
    print(len(jobs), 'jobs', flush=True); res = []; n = 0
    with Pool(7, initializer=E.init) as p:
        for r in p.imap_unordered(work, jobs):
            n += 1; res.append(r)
            if not r['ok']: print('ERR', r, flush=True)
            elif n % 80 == 0: print(n, 'done', time.strftime('%T'), flush=True)
    ok = [r for r in res if r['ok']]
    with open(E.OUT + '/eval_horizon_half.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(ok[0])); w.writeheader(); w.writerows(ok)
    print('DONE', len(ok), 'ok', len(res) - len(ok), 'errors', flush=True)
