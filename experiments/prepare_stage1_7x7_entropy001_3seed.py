"""Run a matched 7x7 Stage 1 entropy-end ablation on seeds 0, 4, and 9."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'logs/final_runs/latest/static_7x7'
manifest = json.loads((BASE / 'seed_0/manifest.json').read_text(encoding='utf-8'))
config = manifest['config']
source = (BASE / 'seed_0/source_snapshot.py').read_text(encoding='utf-8')

for seed in (0, 4, 9):
    other = BASE / f'seed_{seed}'
    baseline = json.loads((other / 'manifest.json').read_text(encoding='utf-8'))
    if baseline['config'] != config or (other / 'source_snapshot.py').read_text(encoding='utf-8') != source:
        raise RuntimeError(f'Baseline seed {seed} does not match the source and config')
    if baseline['arguments']['final_ent_coef'] != .003:
        raise RuntimeError(f'Unexpected baseline entropy for seed {seed}')

def replace_once(old, new):
    global source
    if source.count(old) != 1:
        raise RuntimeError(f'Expected exactly one occurrence of {old!r}')
    source = source.replace(old, new)

# Checkpoint writes happen after completed PPO updates; no update or evaluation rule changes.
replace_once('        self.next_eval = freq\n',
             '        self.next_eval = freq\n        self.next_checkpoint = 1_000_000\n')
replace_once('''            self.evaluate()
            self.next_eval = (self.num_timesteps // self.freq + 1) * self.freq''',
             '''            self.evaluate()
            if self.num_timesteps >= self.next_checkpoint:
                self.model.save(self.out / f'checkpoint_{self.num_timesteps:08d}')
                self.next_checkpoint = (self.num_timesteps // 1_000_000 + 1) * 1_000_000
            self.next_eval = (self.num_timesteps // self.freq + 1) * self.freq''')
compile(source, 'stage1_7x7_entropy001.py', 'exec')

records = []
for seed, owner in [(0, 'chevin77'), (4, 'chevin77'), (9, 'moochy')]:
    slug = f's1-7x7-latest-ent001-s{seed}-10m'
    folder = ROOT / 'kaggle' / slug
    folder.mkdir(parents=True, exist_ok=False)
    args_dict = dict(json.loads((BASE / f'seed_{seed}/manifest.json').read_text(encoding='utf-8'))['arguments'])
    args_dict.update(seed=seed, final_ent_coef=.001, run_name=slug,
                     output_root='/kaggle/working/stage1_7x7_latest_entropy001',
                     config='/kaggle/working/task.json')
    args = []
    for key, value in args_dict.items():
        if key in ('f', 'source_file') or value is None:
            continue
        args.extend(['--' + key.replace('_', '-'), str(value)])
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
    records.append({'id': metadata['id'], 'seed': seed, 'grid': 7,
                    'horizon': 500, 'timesteps': 10000000,
                    'entropy_start': .03, 'entropy_end': .001,
                    'baseline_entropy_end': .003,
                    'baseline_final_dirt': 0, 'baseline_depletions': 0,
                    'checkpoint_frequency': 1000000,
                    'source_sha256': hashlib.sha256(source.encode()).hexdigest(),
                    'status': 'prepared'})
report = ROOT / 'reports/stage1_7x7_entropy001_3seed'
report.mkdir(parents=True, exist_ok=True)
(report / 'batch.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
print(f'Prepared {len(records)} runs in {report}')
