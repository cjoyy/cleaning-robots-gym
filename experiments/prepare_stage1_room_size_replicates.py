"""Replicate the NumPy energy-scaled pilot without changing the training recipe."""

import copy
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
report = root / 'reports/stage1_room_size_ablation'
pilot = json.loads((report / 'batch.json').read_text())
records = []
for row in pilot:
    if row['variant'] != 'energy':
        continue
    slug0 = row['id'].split('/')[1]
    base = root / 'kaggle' / slug0
    cfg = (base / 'task.json').read_text(encoding='utf-8')
    src = (base / 'train.py').read_text(encoding='utf-8')
    assert hashlib.sha256(src.encode()).hexdigest() == row['source_sha256']
    assert 'ArrayDirt' in src and 'DummyVecEnv' in src
    nb0 = json.loads((base / 'run.ipynb').read_text())
    args0 = json.loads((base / 'launch_args.json').read_text())
    meta0 = json.loads((base / 'kernel-metadata.json').read_text())
    for seed, owner in [(1, 'chevin77'), (2, 'moochy')]:
        slug = slug0.removesuffix('-s0') + f'-s{seed}'
        folder = root / 'kaggle' / slug
        folder.mkdir(parents=True, exist_ok=True)
        args = args0.copy()
        args[args.index('--seed') + 1] = str(seed)
        args[args.index('--run-name') + 1] = slug
        nb = copy.deepcopy(nb0)
        code = ''.join(nb['cells'][0]['source'])
        assert code.count(repr(args0)) == 1
        code = code.replace(repr(args0), repr(args))
        compile(code, slug, 'exec')
        nb['cells'][0]['source'] = code.splitlines(True)
        meta = dict(meta0, id=f'{owner}/{slug}', title=slug)
        for name, value in [('run.ipynb', nb), ('kernel-metadata.json', meta),
                            ('launch_args.json', args)]:
            (folder / name).write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
        (folder / 'task.json').write_text(cfg, encoding='utf-8')
        (folder / 'train.py').write_text(src, encoding='utf-8')
        records.append(dict(row, id=meta['id'], seed=seed, replication_of=row['id'],
                            vector_backend='DummyVecEnv', training_device='cpu'))
(report / 'replicate_batch.json').write_text(json.dumps(records, indent=2) + '\n', encoding='utf-8')
