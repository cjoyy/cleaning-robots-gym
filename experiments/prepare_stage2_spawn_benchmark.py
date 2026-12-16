"""Package the scalar and NumPy Stage 2 loops in one private Kaggle notebook."""

import json
from pathlib import Path

root = Path(__file__).resolve().parent
base = root / 'kaggle/s2-14x14-final7-ent003-s0-20m'
source = (base / 'train.py').read_text(encoding='utf-8')
old = """        for p in self.cleanable_cells:
            d = self.dirt[p]
            if self.np_random.random() >= c.dirt_spawn_probability:
                continue
            increment = c.dirt_weights[self._category(d)] * float(self.np_random.uniform(*c.dirt_increment))
            self.dirt[p] = min(c.dmax, d + increment)
            exogenous += self.dirt[p] - d"""
new = """        spawn_draws = self.np_random.random(len(self.cleanable_cells))
        for index in np.flatnonzero(spawn_draws < c.dirt_spawn_probability):
            p = self.cleanable_cells[int(index)]
            d = self.dirt[p]
            increment = c.dirt_weights[self._category(d)] * float(self.np_random.uniform(*c.dirt_increment))
            self.dirt[p] = min(c.dmax, d + increment)
            exogenous += self.dirt[p] - d"""
assert source.count(old) == 1
config = (base / 'task.json').read_text(encoding='utf-8')
assert json.loads(config)['dirt_increment'] == [0., .05]
files = {'train.py': source, 'train_numpy.py': source.replace(old, new), 'task.json': config}
for name in ('benchmark_stage1_vecenv.py', 'benchmark_stage2_dirt_spawn.py'):
    files[name] = (root / name).read_text(encoding='utf-8')
for name, text in files.items():
    if name.endswith('.py'):
        compile(text, name, 'exec')
slug = 's2-14x14-spawn-numpy-bench'
code = (
    "import os,subprocess,sys\nfrom pathlib import Path\n"
    "work=Path('/kaggle/working')\n"
    "subprocess.run([sys.executable,'-m','pip','install','-q',"
    "'stable-baselines3==2.9.2','gymnasium==1.2.0'],check=True)\n"
    "env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')\n"
)
for name, payload in files.items():
    code += f"(work/{name!r}).write_text({payload!r},encoding='utf-8')\n"
code += (
    "subprocess.run([sys.executable,'-u',str(work/'benchmark_stage2_dirt_spawn.py'),"
    "'--task',str(work/'task.json'),'--output',str(work/'spawn_results.json')],check=True,env=env)\n"
)
compile(code, slug, 'exec')
nb = dict(cells=[dict(id='benchmark', cell_type='code', metadata={},
                      execution_count=None, outputs=[], source=code.splitlines(True))],
          metadata=dict(kernelspec=dict(display_name='Python 3', language='python',
                                        name='python3')), nbformat=4, nbformat_minor=5)
meta = dict(id=f'chevin77/{slug}', title=slug, code_file='run.ipynb', language='python',
            kernel_type='notebook', is_private=True, enable_gpu=False, enable_tpu=False,
            enable_internet=True, dataset_sources=[], competition_sources=[], kernel_sources=[])
folder = root / 'kaggle' / slug
folder.mkdir(parents=True, exist_ok=True)
for name, obj in [('run.ipynb', nb), ('kernel-metadata.json', meta)]:
    (folder / name).write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8')
