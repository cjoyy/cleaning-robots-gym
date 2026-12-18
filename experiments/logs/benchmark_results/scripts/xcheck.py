import json, os, re, sys, collections
root = sys.argv[1]
rows = []
for dp, dn, fn in os.walk(root):
    if 'manifest.json' not in fn: continue
    rel = os.path.relpath(dp, root).replace('\\', '/').split('/')
    acct, nb, ver = rel[0], rel[1], rel[2]
    m = json.load(open(os.path.join(dp, 'manifest.json')))
    try: r = json.load(open(os.path.join(dp, 'results.json')))
    except Exception: r = {}
    c = m['config']
    fa = r.get('final_argmax', {})
    cp = os.path.exists(os.path.join(dp, 'checkpoints.json'))
    ncp = len([f for f in os.listdir(dp) if f.startswith('checkpoint_') and f.endswith('.zip')])
    folder_grid = rel[-4] if len(rel) >= 4 else '?'
    rows.append(dict(acct=acct, nb=nb, ver=ver, algo=m['algorithm'].lower(), grid=m['grid'], stage=m['stage'],
        seed=m['training_seed'], ts=r.get('actual_timesteps'), hrs=round(r.get('training_seconds', 0)/3600, 2),
        move=c.get('move_energy'), steps=c.get('max_steps'), smoke=m['smoke_test'], ncp=ncp,
        nb_grid=(re.search(r'(\d+)x\d+', nb) or [0, '?'])[1], path='/'.join(rel)))
json.dump(rows, open(sys.argv[2], 'w'))
print(len(rows), 'seed-runs')
# 1) notebook title vs manifest grid
bad = collections.defaultdict(list)
for x in rows:
    if str(x['grid']) != str(x['nb_grid']): bad[(x['acct'], x['nb'])].append(x)
print('\n== judul notebook != grid manifest')
for k, v in bad.items(): print(k, 'manifest grid =', {x['grid'] for x in v}, 'n=', len(v), 'seeds', sorted(x['seed'] for x in v))
# 2) coverage algo x grid -> seeds
cov = collections.defaultdict(list)
for x in rows: cov[(x['algo'], x['grid'], x['stage'])].append((x['seed'], x['acct']))
print('\n== coverage (algo, grid, stage): jumlah seed unik / total / hilang / ganda')
for k in sorted(cov):
    seeds = [s for s, _ in cov[k]]; u = set(seeds)
    dup = sorted(s for s in u if seeds.count(s) > 1)
    miss = sorted(set(range(10)) - u)
    print(k, len(u), len(seeds), 'hilang', miss, 'ganda', dup)
# 3) incomplete runs
print('\n== run tidak lengkap (ts<40M utk grid!=7, smoke, ncp<4)')
for x in rows:
    full = 10_000_000 if x['grid'] == 7 else 40_000_000
    if x['smoke'] or (x['ts'] or 0) < full * 0.99 or (x['grid'] != 7 and x['ncp'] < 4): print(x['path'], x['ts'], 'smoke', x['smoke'], 'cp', x['ncp'])
