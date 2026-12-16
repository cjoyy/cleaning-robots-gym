"""Prepare comparable 14x14 Stage 1 runs with faster static dirt accounting."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'kaggle/s1-14x14-final7-ent003-s0-40m'
source = (BASE / 'train.py').read_text(encoding='utf-8')
config = json.loads((BASE / 'task.json').read_text(encoding='utf-8'))
base_args = json.loads((BASE / 'launch_args.json').read_text(encoding='utf-8'))

def replace_once(old, new):
    global source
    if source.count(old) != 1:
        raise RuntimeError(f'Expected one occurrence of {old!r}; found {source.count(old)}')
    source = source.replace(old, new)

array_dirt = '''class ArrayDirt:
    """Keep the original cell order while vectorizing aggregate dirt queries."""
    def __init__(self, values):
        self.keys = tuple(values)
        self.index = {p: i for i, p in enumerate(self.keys)}
        self.data = np.array(list(values.values()), dtype=float)
    def __getitem__(self, p):
        return self.data[self.index[p]]
    def __setitem__(self, p, value):
        self.data[self.index[p]] = value
    def values(self):
        return self.data
    def items(self):
        return zip(self.keys, self.data)
    def get(self, p, default=None):
        return self[p] if p in self.index else default


'''
replace_once('class StandaloneCleaningRobotEnv(gym.Env):',
             array_dirt + 'class StandaloneCleaningRobotEnv(gym.Env):')
replace_once('self.dirt = {p:int(map_rng.choice(4,p=c.initial_dirt_probs)) for p in self.cleanable_cells}',
             'self.dirt = ArrayDirt({p:int(map_rng.choice(4,p=c.initial_dirt_probs)) for p in self.cleanable_cells})')
source = source.replace('sum(self.dirt.values())', 'float(self.dirt.data.sum())')
source = source.replace('sum(e.dirt.values())', 'float(e.dirt.data.sum())')
replace_once('sum(d==0 for d in self.dirt.values())',
             'int(np.count_nonzero(self.dirt.data==0))')
replace_once('sum(d<=c.near_clean_fraction*c.dmax for d in self.dirt.values())',
             'int(np.count_nonzero(self.dirt.data<=c.near_clean_fraction*c.dmax))')
replace_once('manifest = dict(schema_version=4,',
             "manifest = dict(environment_implementation='numpy_static_equivalent_v1', schema_version=4,")
replace_once('''            self.evaluate()
            self.next_eval = (self.num_timesteps // self.freq + 1) * self.freq''',
             '''            self.evaluate()
            if self.num_timesteps >= self.next_checkpoint:
                self.model.save(self.out / f'checkpoint_{self.num_timesteps:08d}')
                self.next_checkpoint = (self.num_timesteps // 5000000 + 1) * 5000000
            self.next_eval = (self.num_timesteps // self.freq + 1) * self.freq''')
replace_once('        self.next_eval = freq\n',
             '        self.next_eval = freq\n        self.next_checkpoint = 5000000\n')
compile(source, 'stage1_14x14_numpy.py', 'exec')

records = []
for seed in range(10):
    owner = 'chevin77' if seed in (0, 1, 2, 3) else 'moochy'
    gpu_session = seed in (3, 4, 9)
    slug = f's1-14x14-final7-ent003-np-s{seed}-40m'
    folder = ROOT / 'kaggle' / slug
    folder.mkdir(parents=True, exist_ok=True)
    args = list(base_args)
    for option, value in [('--seed', str(seed)), ('--run-name', slug),
                          ('--eval-freq', '1000000')]:
        args[args.index(option) + 1] = value
    code = "import subprocess,sys\nfrom pathlib import Path\n"
    code += "subprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
    code += "Path('/kaggle/working/task.json').write_text(" + repr(json.dumps(config)) + ")\n"
    code += "Path('/kaggle/working/train.py').write_text(" + repr(source) + ")\n"
    code += "subprocess.run([sys.executable,'-u','/kaggle/working/train.py']+" + repr(args) + ",check=True)\n"
    nb = {'cells': [{'cell_type': 'code', 'metadata': {}, 'execution_count': None,
                     'outputs': [], 'source': code.splitlines(True)}],
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
          'nbformat': 4, 'nbformat_minor': 5}
    metadata = {'id': f'{owner}/{slug}', 'title': slug, 'code_file': 'run.ipynb',
                'language': 'python', 'kernel_type': 'notebook', 'is_private': True,
                'enable_gpu': gpu_session, 'enable_tpu': False, 'enable_internet': True,
                'dataset_sources': [], 'competition_sources': [], 'kernel_sources': []}
    for name, value in [('run.ipynb', nb), ('task.json', config), ('train.py', source),
                        ('launch_args.json', args), ('kernel-metadata.json', metadata)]:
        (folder / name).write_text(value if isinstance(value, str) else json.dumps(value, indent=2), encoding='utf-8')
    records.append({'id': metadata['id'], 'seed': seed, 'timesteps': 40000000,
                    'gpu_session': gpu_session, 'training_device': 'cpu',
                    'eval_frequency': 1000000, 'checkpoint_frequency': 5000000,
                    'source_sha256': hashlib.sha256(source.encode()).hexdigest(),
                    'status': 'prepared'})
report = ROOT / 'reports/stage1_14x14_final7_numpy_10seed'
report.mkdir(parents=True, exist_ok=True)
(report / 'batch.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
print(f'Prepared {len(records)} runs in {report}')
