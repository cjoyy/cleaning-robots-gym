"""Package the paired benchmark with existing task source snapshots."""

import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
benchmark = (root / 'benchmark_stage1_vecenv.py').read_text(encoding='utf-8')
cases = [(1, grid, f's1-roomscale-{grid}x{grid}-control-s0',
          'chevin77' if grid in (7, 14) else 'moochy') for grid in (7, 14, 20)]
cases.append((2, 14, 's2-14x14-final7-ent003-s0-20m', 'moochy'))
rows = []
for stage, grid, base, owner in cases:
    slug = f's{stage}-{grid}x{grid}-vecenv-bench'
    path = root / 'kaggle' / slug
    path.mkdir(parents=True, exist_ok=True)
    src = root / 'kaggle' / base
    files = {'train.py': (src / 'train.py').read_text(encoding='utf-8'),
             'task.json': (src / 'task.json').read_text(encoding='utf-8'), 'bench.py': benchmark}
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
        f"subprocess.run([sys.executable,'-u',str(work/'bench.py'),'--stage',{str(stage)!r},"
        "'--task',str(work/'task.json'),'--output',str(work/'vecenv_results.json')],"
        "check=True,env=env)\n"
    )
    compile(code, slug, 'exec')
    nb = dict(cells=[dict(id='benchmark', cell_type='code', metadata={},
                          execution_count=None, outputs=[], source=code.splitlines(True))],
              metadata=dict(kernelspec=dict(display_name='Python 3', language='python',
                                            name='python3')), nbformat=4, nbformat_minor=5)
    meta = dict(id=f'{owner}/{slug}', title=slug, code_file='run.ipynb',
                language='python', kernel_type='notebook', is_private=True,
                enable_gpu=False, enable_tpu=False, enable_internet=True,
                dataset_sources=[], competition_sources=[], kernel_sources=[])
    for name, obj in [('run.ipynb', nb), ('kernel-metadata.json', meta)]:
        (path / name).write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8')
    rows.append(dict(id=meta['id'], stage=stage, grid=grid, source=base,
                     config_sha256=hashlib.sha256(files['task.json'].encode()).hexdigest(),
                     envs=8, steps_per_run=32768, repetitions_per_backend=2))
report = root / 'reports/vecenv_kaggle_benchmark'
report.mkdir(parents=True, exist_ok=True)
(report / 'batch.json').write_text(json.dumps(rows, indent=2) + '\n', encoding='utf-8')
