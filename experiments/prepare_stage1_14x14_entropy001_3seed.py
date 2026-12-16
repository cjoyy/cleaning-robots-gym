"""Isolate the effect of final entropy 0.001 on three matched 14x14 seeds."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'kaggle/s1-14x14-final7-ent003-np-s0-40m'
SOURCE = (BASE / 'train.py').read_text(encoding='utf-8')
CONFIG = json.loads((BASE / 'task.json').read_text(encoding='utf-8'))
BASE_ARGS = json.loads((BASE / 'launch_args.json').read_text(encoding='utf-8'))
assert BASE_ARGS[BASE_ARGS.index('--final-ent-coef') + 1] == '0.003'
compile(SOURCE, 'stage1_14x14_entropy001.py', 'exec')

records = []
for seed, owner in [(0, 'chevin77'), (4, 'chevin77'), (9, 'moochy')]:
    slug = f's1-14x14-final7-ent001-np-s{seed}-40m'
    folder = ROOT / 'kaggle' / slug
    folder.mkdir(parents=True, exist_ok=False)
    args = list(BASE_ARGS)
    for option, value in [('--seed', str(seed)), ('--run-name', slug),
                          ('--final-ent-coef', '0.001'),
                          ('--output-root', '/kaggle/working/stage1_14x14_ent001_numpy')]:
        args[args.index(option) + 1] = value
    code = "import subprocess,sys\nfrom pathlib import Path\n"
    code += "subprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
    code += "Path('/kaggle/working/task.json').write_text(" + repr(json.dumps(CONFIG)) + ")\n"
    code += "Path('/kaggle/working/train.py').write_text(" + repr(SOURCE) + ")\n"
    code += "subprocess.run([sys.executable,'-u','/kaggle/working/train.py']+" + repr(args) + ",check=True)\n"
    notebook = {'cells': [{'cell_type': 'code', 'metadata': {}, 'execution_count': None,
                           'outputs': [], 'source': code.splitlines(True)}],
                'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
                'nbformat': 4, 'nbformat_minor': 5}
    metadata = {'id': f'{owner}/{slug}', 'title': slug, 'code_file': 'run.ipynb',
                'language': 'python', 'kernel_type': 'notebook', 'is_private': True,
                'enable_gpu': False, 'enable_tpu': False, 'enable_internet': True,
                'dataset_sources': [], 'competition_sources': [], 'kernel_sources': []}
    for name, value in [('run.ipynb', notebook), ('task.json', CONFIG),
                        ('train.py', SOURCE), ('launch_args.json', args),
                        ('kernel-metadata.json', metadata)]:
        (folder / name).write_text(value if isinstance(value, str) else json.dumps(value, indent=2), encoding='utf-8')
    records.append({'id': metadata['id'], 'seed': seed, 'grid': 14,
                    'timesteps': 40000000, 'horizon': 2000,
                    'entropy_start': .03, 'entropy_end': .001,
                    'baseline_entropy_end': .003,
                    'source_sha256': hashlib.sha256(SOURCE.encode()).hexdigest(),
                    'environment_implementation': 'numpy_static_equivalent_v1',
                    'status': 'prepared'})
report = ROOT / 'reports/stage1_14x14_entropy001_3seed'
report.mkdir(parents=True, exist_ok=True)
(report / 'batch.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
print(f'Prepared {len(records)} runs in {report}')
