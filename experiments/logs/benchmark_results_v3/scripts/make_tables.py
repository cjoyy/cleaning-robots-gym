"""Markdown tables of remaining dirt, depletions and return per checkpoint and grid, from eval/eval_primary.csv
(frozen policy; sampling for PPO/TRPO/A2C/SAC, argmax for DQN; 10 episodes per model; random initial battery).
Mean of per-seed episode means, over 10 seeds."""
import csv, os, collections
import numpy as np

EVAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'eval')
rows = list(csv.DictReader(open(os.path.join(EVAL, 'eval_primary.csv'))))
per = collections.defaultdict(list)
for r in rows:
    per[(r['algo'], int(r['grid']), r['ckpt'], r['mode'], r['battery'], r['seed'])].append(r)
agg, init = collections.defaultdict(lambda: ([], [], [])), {}
for k, v in per.items():
    a, g, c, m, b, s = k
    init[g] = float(v[0]['initial_dirt'])
    d, dep, ret = agg[(a, g, c, m, b)]
    d.append(np.mean([float(x['final_dirt']) for x in v])); dep.append(np.mean([float(x['depletions']) for x in v])); ret.append(np.mean([float(x['return']) for x in v]))
CKS = [c for c in ('10m', '20m', '30m', '40m') if any(k[2] == c for k in agg)]
out = ['# Remaining dirt, depletions and return per checkpoint (local evaluation, frozen policy, mean of 10 seeds)', '',
       'Remaining dirt in dirt units (% of initial in brackets); depletions per episode; episode return (raw env reward). Random initial battery '
       '(uniform 0-100), 10 episodes per model. Sampling uses the stochastic policy; DQN has no stochastic policy, so only argmax is reported for it.', '']
for g in (14, 20, 25, 40, 50):
    out += [f'## {g}x{g} (initial dirt {init[g]:.0f})', '',
            '| Algo | ' + ' | '.join(f'{c.upper()} dirt | {c.upper()} depl | {c.upper()} return' for c in CKS) + ' |', '|---|' + '---|' * (3 * len(CKS))]
    for a in ('ppo', 'trpo', 'a2c', 'dqn', 'sac'):
        mode, cells = ('argmax' if a == 'dqn' else 'sample'), []
        for c in CKS:
            key = (a, g, c, mode, 'random')
            if key not in agg: cells += ['-'] * 3; continue
            d, dep, ret = agg[key]
            cells += [f'{np.mean(d):.1f} ({100 * np.mean(d) / init[g]:.1f}%)', f'{np.mean(dep):.2f}', f'{np.mean(ret):.0f}']
        out.append(f'| {a.upper()}{" (argmax)" if a == "dqn" else ""} | ' + ' | '.join(cells) + ' |')
    out.append('')
open(os.path.join(EVAL, 'table_eval_primary.md'), 'w', encoding='utf-8').write('\n'.join(out))
print('\n'.join(out))
