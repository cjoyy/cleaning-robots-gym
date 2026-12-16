"""Separate energy cost from training duration on the room-size pilot."""

import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
pilot = root / 'reports/stage1_room_size_pilot/batch.json'
report = root / 'reports/stage1_room_size_ablation'
report.mkdir(parents=True, exist_ok=True)
rows = []
for item in json.loads(pilot.read_text()):
    grid = item['grid']
    if grid not in (14, 20) or item['variant'] != 'control':
        continue
    control = item['id'].split('/')[1]
    base = root / 'kaggle' / control
    source = (base / 'train.py').read_text(encoding='utf-8')
    base_config = json.loads((base / 'task.json').read_text())
    base_args = json.loads((base / 'launch_args.json').read_text())
    for variant, owner in [('energy', 'chevin77'), ('budget', 'moochy')]:
        slug = f's1-roomscale-{grid}x{grid}-{variant}-s0'
        config = base_config.copy()
        args = base_args.copy()
        budget = item['timesteps']
        decay_fraction = 1.
        if variant == 'energy':
            factor = (7 / grid) ** 2
            for key in ('move_energy', 'clean_energy', 'stay_energy'):
                config[key] = [round(x * factor, 8) for x in config[key]]
        else:
            budget *= 5
            # Reach the same floors at the same absolute step as the control.
            decay_fraction = .2
        for key, value in {
            '--timesteps': str(budget),
            '--lr-decay-fraction': str(decay_fraction),
            '--entropy-decay-fraction': str(decay_fraction),
            '--run-name': slug,
            '--output-root': '/kaggle/working/stage1_room_size_ablation',
        }.items():
            args[args.index(key) + 1] = value
        code = (
            "import subprocess,sys\nfrom pathlib import Path\n"
            "work=Path('/kaggle/working')\n"
            "subprocess.run([sys.executable,'-m','pip','install','-q',"
            "'stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
            f"(work/'train.py').write_text({source!r},encoding='utf-8')\n"
            f"(work/'task.json').write_text({json.dumps(config)!r},encoding='utf-8')\n"
            f"subprocess.run([sys.executable,'-u',str(work/'train.py')]+{args!r},check=True)\n"
        )
        compile(code, slug, 'exec')
        notebook = dict(cells=[dict(id='training', cell_type='code', metadata={},
                                    execution_count=None, outputs=[], source=code.splitlines(True))],
                        metadata=dict(kernelspec=dict(display_name='Python 3', language='python',
                                                      name='python3')), nbformat=4, nbformat_minor=5)
        metadata = dict(id=f'{owner}/{slug}', title=slug, code_file='run.ipynb',
                        language='python', kernel_type='notebook', is_private=True,
                        enable_gpu=False, enable_tpu=False, enable_internet=True,
                        dataset_sources=[], competition_sources=[], kernel_sources=[])
        path = root / 'kaggle' / slug
        path.mkdir(parents=True, exist_ok=True)
        for name, value in [('run.ipynb', notebook), ('kernel-metadata.json', metadata),
                            ('task.json', config), ('launch_args.json', args)]:
            (path / name).write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
        (path / 'train.py').write_text(source, encoding='utf-8')
        rows.append(dict(id=metadata['id'], control=item['id'], seed=0, grid=grid, variant=variant,
                         timesteps=budget, horizon=item['horizon'], decay_fraction=decay_fraction,
                         decay_end_timestep=item['timesteps'], tail_weight=config['tail_weight'],
                         energy={key: config[key] for key in ('move_energy', 'clean_energy', 'stay_energy')},
                         source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                         eval_every=1000000, checkpoint_every=1000000))
(report / 'batch.json').write_text(json.dumps(rows, indent=2) + '\n', encoding='utf-8')
