"""Package the matched 14x14 validation and one optional 7x7 pilot."""

import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
source = (root / 'continue_stage1_14x14_rank.py').read_text(encoding='utf-8')
report = root / 'reports/stage1_14x14_entropy001_validation'
report.mkdir(parents=True, exist_ok=True)
baseline = json.loads((root / 'reports/stage1_14x14_final7_numpy_10seed/batch.json').read_text())
rows = []

for grid, seed in [(14, s) for s in range(10)] + [(7, 0)]:
    if grid == 14:
        record = next(r for r in baseline if r['seed'] == seed)
        owner, parent_slug = record['id'].split('/')
        base = root / 'kaggle' / parent_slug
        logs = root / 'logs/kaggle/stage1_14x14_final7_numpy_10seed' / f'seed{seed}'
        model = next(logs.rglob('last_model.zip'))
        runner = base / 'train.py'
        config = json.loads((base / 'task.json').read_text())
        initial = [record['final_dirt'], record['depletions']]
        local = seed in (6, 7, 9)
        gpu_session = seed == 3
    else:
        base = root / 'logs/final_runs/latest/static_7x7/seed_0'
        model = base / 'last_model.zip'
        runner = base / 'source_snapshot.py'
        config = json.loads((base / 'manifest.json').read_text())['config']
        result = json.loads((base / 'results.json').read_text())['final_policy']
        initial = [result['remaining_dirt'], result['depletions']]
        owner = parent_slug = None
        local, gpu_session = True, False
    slug = f's1-{grid}x{grid}-validate-ent001-lr3em6-s{seed}-10m'
    checksum = hashlib.sha256(model.read_bytes()).hexdigest()
    flags = ['--seed', str(seed), '--rank-coef', '0', '--steps', '10000000',
             '--learning-rate', '3e-6', '--entropy', '0.001', '--eval-every', '1000000',
             '--checkpoint-every', '1000000', '--expected', *map(str, initial)]
    folder = root / 'kaggle' / slug
    folder.mkdir(parents=True, exist_ok=True)
    files = {'task.json': json.dumps(config, indent=2),
             'train.py': runner.read_text(encoding='utf-8'), 'continue.py': source}
    for name, contents in files.items():
        (folder / name).write_text(contents, encoding='utf-8')
    if not local:
        code = (
            "import hashlib,subprocess,sys\nfrom pathlib import Path\n"
            "work=Path('/kaggle/working')\n"
            "subprocess.run([sys.executable,'-m','pip','install','-q',"
            "'stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
        )
        for name, contents in files.items():
            code += f"(work/{name!r}).write_text({contents!r},encoding='utf-8')\n"
        code += (
            "parents=[p for p in Path('/kaggle/input').rglob('last_model.zip') "
            f"if {parent_slug!r} in p.parts]\n"
            "assert len(parents)==1,parents\n"
            f"assert hashlib.sha256(parents[0].read_bytes()).hexdigest()=={checksum!r}\n"
            "subprocess.run([sys.executable,'-u',str(work/'continue.py'),"
            "'--parent',str(parents[0]),'--config',str(work/'task.json'),"
            f"'--output',str(work/{slug!r})]+{flags!r},check=True)\n"
        )
        compile(code, slug, 'exec')
        notebook = dict(cells=[dict(id='training', cell_type='code', metadata={},
                                    execution_count=None, outputs=[], source=code.splitlines(True))],
                        metadata=dict(kernelspec=dict(display_name='Python 3', language='python',
                                                      name='python3')), nbformat=4, nbformat_minor=5)
        metadata = dict(id=f'{owner}/{slug}', title=slug, code_file='run.ipynb',
                        language='python', kernel_type='notebook', is_private=True,
                        enable_gpu=gpu_session, enable_tpu=False, enable_internet=True,
                        dataset_sources=[], competition_sources=[],
                        kernel_sources=[f'{owner}/{parent_slug}'])
        for name, obj in [('run.ipynb', notebook), ('kernel-metadata.json', metadata)]:
            (folder / name).write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8')
    rows.append(dict(grid=grid, seed=seed, slug=slug, id=None if local else f'{owner}/{slug}',
                     parent=str(model.relative_to(root)), parent_sha256=checksum,
                     initial_dirt=initial[0], initial_depletions=initial[1],
                     horizon=config['max_steps'], extra_steps=10000000, entropy=.001,
                     learning_rate=3e-6, optimizer='fresh Adam', gpu_session=gpu_session,
                     training_device='cpu', eval_every=1000000, checkpoint_every=1000000,
                     flags=flags))
(report / 'batch.json').write_text(json.dumps(rows, indent=2) + '\n', encoding='utf-8')
