"""Test one room-size scaling rule with a matched last-dirt reward ablation."""

from collections import deque
import json
import math
from pathlib import Path

import audit_stage1_14x14_policy_trajectory as audit


root = Path(__file__).resolve().parent
base = root / 'kaggle/s1-20x20-final7-ent003-np-s0-40m'
source = (base / 'train.py').read_text(encoding='utf-8')
base_config = json.loads((base / 'task.json').read_text())
base_args = json.loads((base / 'launch_args.json').read_text())
audit.SOURCE = base / 'train.py'
Config, Env = audit.load_environment()


def replace_once(old, new):
    global source
    assert source.count(old) == 1
    source = source.replace(old, new)


replace_once('    remaining_exponent: float = 1.', '    tail_weight: float = 0.\n    remaining_exponent: float = 1.')
replace_once('            if before > 0 and after == 0:',
             "            parts['global_cleanliness'] += c.tail_weight * np.expm1(-after / 5.)\n"
             '            if before > 0 and after == 0:')
source = source.replace('5000000', '1000000')
compile(source, 'train.py', 'exec')

rows = []
for grid in (7, 14, 20):
    cfg = dict(base_config, grid_size=grid, move_energy=[1., 1.], clean_energy=[2., 2.],
               stay_energy=[.1, .1])
    env = Env(Config(**cfg))
    _, info = env.reset(seed=cfg['map_seed'])
    n = len(env.cleanable_cells)
    horizon = 500 * round(n / 43)
    budget = horizon * 4000
    queue = deque([env.dock])
    distance = {env.dock: 0}
    while queue:
        row, col = queue.popleft()
        for dr, dc in env.DELTAS:
            pos = row + dr, col + dc
            if env._valid(pos) and pos not in distance:
                distance[pos] = distance[(row, col)] + 1
                queue.append(pos)
    assert all(p in distance for p in env.cleanable_cells)
    farthest = max(distance.values())
    roundtrip = 2 * farthest + 3 * cfg['clean_energy'][0]
    assert roundtrip < cfg['capacity']
    base_last_unit = cfg['alpha_global'] / (cfg['dmax'] * n)
    reference_last_unit = cfg['alpha_global'] / (cfg['dmax'] * 43)
    weight = (reference_last_unit - base_last_unit) / -math.expm1(-1 / 5)
    variants = [('control', 0.)] if grid == 7 else [('control', 0.), ('tail', weight)]
    for name, strength in variants:
        owner = 'chevin77' if name == 'control' else 'moochy'
        slug = f's1-roomscale-{grid}x{grid}-{name}-s0'
        config = dict(cfg, max_steps=horizon, tail_weight=strength)
        args = base_args.copy()
        for key, value in {'--grid': str(grid), '--horizon': str(horizon),
                           '--timesteps': str(budget), '--eval-freq': '1000000',
                           '--run-name': slug,
                           '--output-root': '/kaggle/working/stage1_roomscale'}.items():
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
        nb = dict(cells=[dict(id='training', cell_type='code', metadata={},
                              execution_count=None, outputs=[], source=code.splitlines(True))],
                  metadata=dict(kernelspec=dict(display_name='Python 3', language='python',
                                                name='python3')), nbformat=4, nbformat_minor=5)
        meta = dict(id=f'{owner}/{slug}', title=slug, code_file='run.ipynb',
                    language='python', kernel_type='notebook', is_private=True,
                    enable_gpu=False, enable_tpu=False, enable_internet=True,
                    dataset_sources=[], competition_sources=[], kernel_sources=[])
        path = root / 'kaggle' / slug
        path.mkdir(parents=True, exist_ok=True)
        for filename, value in [('run.ipynb', nb), ('kernel-metadata.json', meta),
                                ('task.json', config), ('launch_args.json', args)]:
            (path / filename).write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
        (path / 'train.py').write_text(source, encoding='utf-8')
        rows.append(dict(id=meta['id'], grid=grid, variant=name, seed=0, cleanable_cells=n,
                         initial_dirt=info['initial_dirt'], horizon=horizon, timesteps=budget,
                         target_episodes=4000, tail_weight=strength, tail_dirt_scale=5.,
                         last_unit_penalty=base_last_unit + strength * -math.expm1(-1 / 5),
                         max_extra_penalty=strength, farthest_dock_steps=farthest,
                         roundtrip_and_one_max_dirty_cell_energy=roundtrip))
    env.close()

report = root / 'reports/stage1_room_size_pilot'
report.mkdir(parents=True, exist_ok=True)
(report / 'batch.json').write_text(json.dumps(rows, indent=2) + '\n', encoding='utf-8')
for row in rows:
    print(row['id'], row['cleanable_cells'], row['horizon'], row['timesteps'],
          round(row['last_unit_penalty'], 4), row['roundtrip_and_one_max_dirty_cell_energy'])
