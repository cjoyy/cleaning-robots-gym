"""Continue the existing 20x20 PPO last models for 40M more transitions."""

import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
baseline = root / 'reports/stage1_20x20_final7_numpy_3seed/batch.json'
source = (root / 'continue_stage1_14x14_rank.py').read_text(encoding='utf-8')
out = root / 'reports/stage1_20x20_extend_2seed'
out.mkdir(parents=True, exist_ok=True)
records = []
for row in json.loads(baseline.read_text()):
    seed = row['seed']
    if seed not in (0, 2):
        continue
    owner, parent_slug = row['id'].split('/')
    base = root / 'kaggle' / parent_slug
    configs = json.loads((base / 'launch_args.json').read_text())
    args = dict(zip(configs[::2], configs[1::2]))
    runner = (base / 'train.py').read_text(encoding='utf-8')
    assert hashlib.sha256(runner.encode()).hexdigest() == row['source_sha256']
    config = (base / 'task.json').read_text(encoding='utf-8')
    parent_folder = root / 'logs/kaggle/stage1_20x20_final7_numpy_3seed' / f'seed{seed}'
    model = next(parent_folder.rglob('last_model.zip'))
    sha = hashlib.sha256(model.read_bytes()).hexdigest()
    slug = f's1-20x20-extend40m-s{seed}'
    flags = ['--seed', str(seed), '--rank-coef', '0', '--resume-adam', '--steps', '40000000',
             '--learning-rate', args['--final-learning-rate'], '--entropy', args['--final-ent-coef'],
             '--eval-every', '1000000', '--checkpoint-every', '1000000',
             '--expected', str(row['final_dirt']), str(row['depletions'])]
    code = (
        "import hashlib,subprocess,sys\nfrom pathlib import Path\n"
        "work=Path('/kaggle/working')\n"
        "subprocess.run([sys.executable,'-m','pip','install','-q',"
        "'stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
    )
    for name, content in [('train.py', runner), ('continue.py', source), ('task.json', config)]:
        code += f"(work/{name!r}).write_text({content!r},encoding='utf-8')\n"
    code += (
        "parents=[p for p in Path('/kaggle/input').rglob('last_model.zip') "
        f"if {parent_slug!r} in p.parts]\n"
        "assert len(parents)==1,parents\n"
        f"assert hashlib.sha256(parents[0].read_bytes()).hexdigest()=={sha!r}\n"
        "subprocess.run([sys.executable,'-u',str(work/'continue.py'),"
        "'--parent',str(parents[0]),'--config',str(work/'task.json'),"
        f"'--output',str(work/{slug!r})]+{flags!r},check=True)\n"
    )
    compile(code, slug, 'exec')
    folder = root / 'kaggle' / slug
    folder.mkdir(parents=True, exist_ok=True)
    notebook = dict(cells=[dict(id='training', cell_type='code', metadata={},
                                execution_count=None, outputs=[], source=code.splitlines(True))],
                    metadata=dict(kernelspec=dict(display_name='Python 3', language='python',
                                                  name='python3')), nbformat=4, nbformat_minor=5)
    metadata = dict(id=f'{owner}/{slug}', title=slug, code_file='run.ipynb',
                    language='python', kernel_type='notebook', is_private=True,
                    enable_gpu=False, enable_tpu=False, enable_internet=True,
                    dataset_sources=[], competition_sources=[], kernel_sources=[row['id']])
    for name, value in [('run.ipynb', notebook), ('kernel-metadata.json', metadata)]:
        (folder / name).write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    records.append(dict(id=metadata['id'], parent=row['id'], parent_sha256=sha, seed=seed,
                        horizon=row['horizon'], parent_dirt=row['final_dirt'],
                        parent_depletions=row['depletions'], additional_timesteps=40000000,
                        learning_rate=float(args['--final-learning-rate']),
                        entropy=float(args['--final-ent-coef']), optimizer='restored Adam',
                        eval_every=1000000, checkpoint_every=1000000))
(out / 'batch.json').write_text(json.dumps(records, indent=2) + '\n', encoding='utf-8')
print(f'Prepared {len(records)} runs in {out}')
