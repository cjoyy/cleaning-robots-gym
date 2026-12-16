"""Package matched PPO continuations for the 14x14 entropy comparison."""

import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
base = root / 'kaggle/s1-14x14-final7-ent003-np-s0-40m'
files = {
    'task.json': (base / 'task.json').read_text(encoding='utf-8'),
    'train.py': (base / 'train.py').read_text(encoding='utf-8'),
    'continue.py': (root / 'continue_stage1_14x14_rank.py').read_text(encoding='utf-8'),
}
parents = [
    (4, 'chevin77/s1-14x14-final7-ent003-np-tailactor-s4-40m',
     'stage1_14x14_argmax_convergence/tail_actor/seed4', (0, 0)),
    (6, 'moochy/s1-14x14-long80m-s6-lr3em6',
     'stage1_14x14_long80m/seed6/lr3em6', (0, 0)),
    (9, 'chevin77/s1-14x14-long80m-s9-lr3em6',
     'stage1_14x14_long80m/seed9/lr3em6', (3, 0)),
]

rows = []
for seed, parent, log_folder, initial in parents:
    owner, parent_slug = parent.split('/')
    paths = list((root / 'logs/kaggle' / log_folder).rglob('last_model.zip'))
    if len(paths) != 1:
        raise ValueError(f'Expected one parent model for seed {seed}: {paths}')
    sha = hashlib.sha256(paths[0].read_bytes()).hexdigest()
    for entropy, suffix in [('0.003', '003'), ('0.001', '001')]:
        slug = f's1-14x14-ent-pair-s{seed}-{suffix}-10m'
        flags = ['--seed', str(seed), '--rank-coef', '0', '--steps', '10000000',
                 '--learning-rate', '3e-6', '--entropy', entropy, '--eval-every', '1000000',
                 '--checkpoint-every', '1000000', '--expected', *map(str, initial)]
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
            f"assert hashlib.sha256(parents[0].read_bytes()).hexdigest()=={sha!r}\n"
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
                        enable_gpu=False, enable_tpu=False, enable_internet=True,
                        dataset_sources=[], competition_sources=[], kernel_sources=[parent])
        folder = root / 'kaggle' / slug
        folder.mkdir(parents=True, exist_ok=True)
        for name, obj in [('run.ipynb', notebook), ('kernel-metadata.json', metadata)]:
            (folder / name).write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8')
        rows.append(dict(id=metadata['id'], parent=parent, parent_sha256=sha, seed=seed,
                         initial_dirt=initial[0], initial_depletion=initial[1],
                         entropy=float(entropy), learning_rate=3e-6, timesteps=10000000,
                         eval_every=1000000, checkpoint_every=1000000))

report = root / 'reports/stage1_14x14_argmax_convergence/entropy_pair_batch.json'
report.write_text(json.dumps(rows, indent=2) + '\n', encoding='utf-8')
print(f'Prepared {len(rows)} runs in {report}')
