"""Pair the room-scale tail weight with verified 14x14 low-energy controls."""

import json
from pathlib import Path

root = Path(__file__).resolve().parent
report = root / 'reports/stage1_room_size_ablation'
controls = json.loads((report / 'replicate_14_results_verified.json').read_text())
pilot = json.loads((root / 'reports/stage1_room_size_pilot/batch.json').read_text())
weight = next(row['tail_weight'] for row in pilot if row['grid'] == 14 and row['variant'] == 'tail')
results = []
for row in controls:
    if row['replay']['final_dirt'] <= 0 or row['replay']['depletions'] != 0:
        continue
    owner, old_slug = row['id'].split('/')
    slug = old_slug.replace('-energy-', '-energy-tail-')
    parent = root / 'kaggle' / old_slug
    target = root / 'kaggle' / slug
    target.mkdir(parents=True, exist_ok=True)
    config0 = json.loads((parent / 'task.json').read_text())
    assert config0['tail_weight'] == 0
    config = dict(config0, tail_weight=weight)
    source = (parent / 'train.py').read_text(encoding='utf-8')
    args0 = json.loads((parent / 'launch_args.json').read_text())
    args = args0.copy()
    args[args.index('--run-name') + 1] = slug
    nb = json.loads((parent / 'run.ipynb').read_text())
    code = ''.join(nb['cells'][0]['source'])
    for old, new in [(repr(json.dumps(config0)), repr(json.dumps(config))),
                     (repr(args0), repr(args))]:
        assert code.count(old) == 1
        code = code.replace(old, new)
    compile(code, slug, 'exec')
    nb['cells'][0]['source'] = code.splitlines(True)
    meta = dict(json.loads((parent / 'kernel-metadata.json').read_text()),
                id=f'{owner}/{slug}', title=slug)
    for filename, value in [('run.ipynb', nb), ('kernel-metadata.json', meta),
                            ('task.json', config), ('launch_args.json', args)]:
        (target / filename).write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    (target / 'train.py').write_text(source, encoding='utf-8')
    flags = dict(zip(args[::2], args[1::2]))
    results.append(dict(id=meta['id'], control=row['id'], seed=row['seed'],
                        grid=14, tail_weight=weight, timesteps=int(flags['--timesteps']),
                        lr_start=float(flags['--learning-rate']), lr_end=float(flags['--final-learning-rate']),
                        entropy_start=float(flags['--ent-coef']), entropy_end=float(flags['--final-ent-coef']),
                        source_sha256=row['source_sha256'], eval_every=1000000, checkpoint_every=1000000))
(report / 'low_energy_tail_batch.json').write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
print(f'Prepared {len(results)} matched reward ablations')
