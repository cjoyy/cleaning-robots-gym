"""Prepare three 20x20 Stage 1 runs from the verified 14x14 NumPy source."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'kaggle/s1-14x14-final7-ent003-np-s0-40m'
source = (BASE / 'train.py').read_text(encoding='utf-8')
config = json.loads((BASE / 'task.json').read_text(encoding='utf-8'))
base_args = json.loads((BASE / 'launch_args.json').read_text(encoding='utf-8'))

def replace_once(old, new):
    global source
    if source.count(old) != 1:
        raise RuntimeError(f'Expected one occurrence of {old!r}, got {source.count(old)}')
    source = source.replace(old, new)

replace_once('not in (3,4,7,14)', 'not in (3,4,7,14,20)')
replace_once('choices=[3,4,7,14]', 'choices=[3,4,7,14,20]')
replace_once('''                          {(2*r+dr-1,2*col+dc-1)
                           for r,col in ((2,4),(3,6),(4,2),(5,5),(6,3))
                           for dr in (0,1) for dc in (0,1)})''',
             '''                          {(2*r+dr-1,2*col+dc-1)
                           for r,col in ((2,4),(3,6),(4,2),(5,5),(6,3))
                           for dr in (0,1) for dc in (0,1)} if c.grid_size==14 else
                          {(rr,cc)
                           for r,col in ((2,4),(3,6),(4,2),(5,5),(6,3))
                           for rr in range((r-1)*20//7+1,r*20//7+1)
                           for cc in range((col-1)*20//7+1,col*20//7+1)})''')
compile(source, 'stage1_20x20_numpy.py', 'exec')

latest = json.loads((ROOT / 'logs/final_runs/latest/static_7x7/seed_0/manifest.json').read_text(encoding='utf-8'))
latest_config = latest['config']
config.update(grid_size=20, max_steps=4000)
scale = (7 / 20) ** 2
for key in ('move_energy', 'clean_energy', 'stay_energy'):
    config[key] = [round(value * scale, 8) for value in latest_config[key]]

records = []
for seed in range(3):
    owner = 'chevin77' if seed < 2 else 'moochy'
    slug = f's1-20x20-final7-ent003-np-s{seed}-40m'
    folder = ROOT / 'kaggle' / slug
    folder.mkdir(parents=True, exist_ok=False)
    args = list(base_args)
    for option, value in [('--grid', '20'), ('--horizon', '4000'),
                          ('--seed', str(seed)), ('--run-name', slug),
                          ('--output-root', '/kaggle/working/stage1_20x20_final7_numpy')]:
        args[args.index(option) + 1] = value
    code = "import subprocess,sys\nfrom pathlib import Path\n"
    code += "subprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
    code += "Path('/kaggle/working/task.json').write_text(" + repr(json.dumps(config)) + ")\n"
    code += "Path('/kaggle/working/train.py').write_text(" + repr(source) + ")\n"
    code += "subprocess.run([sys.executable,'-u','/kaggle/working/train.py']+" + repr(args) + ",check=True)\n"
    notebook = {'cells': [{'cell_type': 'code', 'metadata': {}, 'execution_count': None,
                           'outputs': [], 'source': code.splitlines(True)}],
                'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
                'nbformat': 4, 'nbformat_minor': 5}
    metadata = {'id': f'{owner}/{slug}', 'title': slug, 'code_file': 'run.ipynb',
                'language': 'python', 'kernel_type': 'notebook', 'is_private': True,
                'enable_gpu': False, 'enable_tpu': False, 'enable_internet': True,
                'dataset_sources': [], 'competition_sources': [], 'kernel_sources': []}
    for name, value in [('run.ipynb', notebook), ('task.json', config),
                        ('train.py', source), ('launch_args.json', args),
                        ('kernel-metadata.json', metadata)]:
        (folder / name).write_text(value if isinstance(value, str) else json.dumps(value, indent=2), encoding='utf-8')
    records.append({'id': metadata['id'], 'seed': seed, 'grid': 20,
                    'horizon': 4000, 'timesteps': 40000000,
                    'entropy_start': .03, 'entropy_end': .003,
                    'battery_costs': {k: config[k] for k in ('move_energy', 'clean_energy', 'stay_energy')},
                    'obstacle_rule': 'area-preserving 7x7 cell partition mapped to 20x20',
                    'environment_implementation': 'numpy_static_equivalent_v1',
                    'eval_frequency': 1000000, 'checkpoint_frequency': 5000000,
                    'source_sha256': hashlib.sha256(source.encode()).hexdigest(),
                    'status': 'prepared'})
report = ROOT / 'reports/stage1_20x20_final7_numpy_3seed'
report.mkdir(parents=True, exist_ok=True)
(report / 'batch.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
print(f'Prepared {len(records)} runs in {report}')
