"""Build standalone Kaggle notebooks using environment code and configs from the archive."""

import argparse
import ast
from collections import deque
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from pprint import pformat
import random
import re

import nbformat as nbf


HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
LATEST = EXPERIMENTS / 'logs/final_runs/latest'
STATIC_50 = EXPERIMENTS / 'kaggle/s1-50-a40-e005-r1024-seed3'  # environment source only
SCRATCH_50 = EXPERIMENTS / 'logs/kaggle/scale_discharge/s1-50x50-discharge1p0-s0-10m'
DYNAMIC_14 = EXPERIMENTS / 'colab/s2-14x14-s3-eval1m-20m'
DYNAMIC_50 = EXPERIMENTS / 'logs/kaggle/scale50_tuning/s2-50x50-discharge1p0-s0-10m'
OUTPUT = EXPERIMENTS / 'kaggle/joy_benchmark'
ALGORITHMS = ('PPO', 'TRPO', 'DQN', 'A2C', 'SAC')
GRIDS = (7, 14, 20, 25, 40, 50)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


SCATTERED_COUNTS = {14: 14, 20: 28, 25: 44, 40: 112, 50: 175}  # about 7.0% of the cells


def scattered_layout(grid, count, seed=2026, candidates=40):
    """Deterministic blue-noise layout: single, non-adjacent obstacles spread evenly over the grid.

    Cells use the environment's 1-based coordinates. The dock cell (1, 1) and its neighbours stay free,
    and every free cell is reachable from the dock.
    """
    rng = random.Random(seed * 1000 + grid)
    cells = [(row, column) for row in range(1, grid + 1) for column in range(1, grid + 1)
             if not (row <= 2 and column <= 2)]
    chosen, taken = [], set()

    def free(cell):
        return all((cell[0] + dr, cell[1] + dc) not in taken for dr in (-1, 0, 1) for dc in (-1, 0, 1))

    while len(chosen) < count:
        pool = [cell for cell in rng.sample(cells, min(candidates, len(cells))) if free(cell)]
        if not pool:
            continue
        cell = pool[0] if not chosen else max(pool, key=lambda q: min(
            (q[0] - a) ** 2 + (q[1] - b) ** 2 for a, b in chosen))
        chosen.append(cell)
        taken.add(cell)
    reached, queue = {(1, 1)}, deque([(1, 1)])
    while queue:
        row, column = queue.popleft()
        for step in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            cell = (row + step[0], column + step[1])
            if 1 <= cell[0] <= grid and 1 <= cell[1] <= grid and cell not in taken and cell not in reached:
                reached.add(cell)
                queue.append(cell)
    assert len(reached) == grid * grid - count, f'{grid}x{grid} layout leaves unreachable cells'
    return tuple(sorted(chosen))


# grid -> (Move energy per step, horizon) for the static 40x40 and 50x50 profiles.
LARGE_ENERGY = {40: (.03, 10_000), 50: (.02, 15_000)}


def remove_stay(code):
    """Drop the Stay action from a static environment source: six actions remain (N, S, E, W, Clean, Charge).

    In the static stage dirt never grows, so waiting is never useful; the archived policies used Stay mainly
    to park for free. Stay was the last action index, so the remaining indices keep their meaning.
    """
    edits = [("ACTIONS = ('N','S','E','W','Clean','Charge','Stay')", "ACTIONS = ('N','S','E','W','Clean','Charge')"),
             ('self.action_space = spaces.Discrete(7)', 'self.action_space = spaces.Discrete(6)'),
             ("raise ValueError('Action must be an integer in 0..6')", "raise ValueError('Action must be an integer in 0..5')"),
             ("        else:\n            parts['stay'] = -c.stay_cost\n"
              "            self.battery = max(0.,self.battery-discharge_factor*float(c.stay_energy[0]))\n", '')]
    for old, new in edits:
        assert code.count(old) == 1, old
        code = code.replace(old, new)
    return code


def battery_zero_relocation(code):
    """Penalise every action that leaves the battery at zero, wherever the robot is.

    Paper rule: relocation when the battery is 0 and the robot is away from the dock. Here the
    position condition is dropped: any action except Charge that ends with battery 0 triggers the
    relocation penalty, so a robot stuck at the dock with an empty battery pays again for every
    non-Charge action (moves, blocked moves, Clean). Charge raises the battery above 0 at the dock,
    so it is never penalised. The relocation itself is a no-op when the robot is already at the dock.
    """
    old = 'depleted = self.battery==0 and self.pos!=self.dock'
    new = 'depleted = self.battery==0 and a!=5  # any non-Charge action that ends at battery 0'
    assert code.count(old) == 1, old
    return code.replace(old, new)


def environment_source(path, extend_grid=False):
    source = path.read_text(encoding='utf-8')
    lines = source.splitlines(keepends=True)
    names = {'TaskConfig', 'ArrayDirt', 'StandaloneCleaningRobotEnv', 'evaluate_model'}
    blocks = []
    for node in ast.parse(source).body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names:
            first_line = min([node.lineno, *(decorator.lineno for decorator in node.decorator_list)])
            blocks.append(''.join(lines[first_line - 1:node.end_lineno]))
    assert len(blocks) in (3, 4)
    code = '\n\n'.join(blocks)
    if extend_grid:
        code, size_edits = re.subn(r'c\.grid_size not in \([^\n]+?\) or',
                                   'c.grid_size not in OBSTACLES_BY_GRID or', code)
        code, layout_edits = re.subn(r'        self\.obstacles = .*?\n(?=        self\.cells)',
                                     '        self.obstacles = set(OBSTACLES_BY_GRID[c.grid_size])\n',
                                     code, flags=re.DOTALL)
        assert (size_edits, layout_edits) == (1, 1)
    compile(code, str(path), 'exec')
    return code


def inputs():
    paths = {
        'static7': LATEST / 'static_7x7/seed_0/source_snapshot.py',
        'dynamic7': LATEST / 'dynamic_7x7/seed_0/source_snapshot.py',
        'dynamic14': DYNAMIC_14 / 'train.py',
        'static_large': STATIC_50 / 'train.py',
        'dynamic50': DYNAMIC_50 / 'train.py',
    }
    sources = {key: environment_source(path, extend_grid=key in ('static_large', 'dynamic14', 'dynamic50'))
               for key, path in paths.items()}
    vector14 = DYNAMIC_14.parent / 's2-14x14-s3-spawn_vector-20m/train.py'
    sources['dynamic_inferred'] = environment_source(vector14, extend_grid=True)
    # static_large is used only by the static 14x14-50x50 profiles.
    sources['static_large'] = battery_zero_relocation(remove_stay(sources['static_large']))
    compile(sources['static_large'], 'static_large', 'exec')
    references = {key: path.relative_to(EXPERIMENTS.parent).as_posix() for key, path in paths.items()}
    references['dynamic_inferred'] = vector14.relative_to(EXPERIMENTS.parent).as_posix()

    # Read Joy's 20 obstacle positions directly from the 14x14 Colab runner.
    tree = ast.parse(paths['dynamic14'].read_text(encoding='utf-8'))
    layout = next(node.value for node in ast.walk(tree) if isinstance(node, ast.Assign)
                  and any(isinstance(target, ast.Attribute) and target.attr == 'obstacles'
                          for target in node.targets))
    small_layout = tuple(sorted(ast.literal_eval(layout.orelse.body)))
    # 7x7 keeps the archived layout. Every larger grid uses the scattered layout below (about 7% obstacles),
    # which replaces Joy's block layout (14/20/25) and the five 7x7 cells reused for 40/50.
    obstacles = {grid: small_layout if grid == 7 else scattered_layout(grid, SCATTERED_COUNTS[grid])
                 for grid in GRIDS}
    standard = dict(n_steps=256, batch_size=256, n_epochs=4, clip_range=.1, target_kl=.01,
                    max_grad_norm=.5, gamma=.995, gae_lambda=.995, vf_coef=.5,
                    learning_rate=1e-4, final_learning_rate=1e-6, ent_coef=.03, final_ent_coef=.003)

    def profile(task, env, timesteps, interval, provenance, validation=32, final=100, **ppo):
        return dict(task=task, environment=env, timesteps=timesteps, eval_interval=interval,
                    validation_episodes=validation, final_episodes=final, n_envs=8, checkpoint_interval=10_000_000,
                    reward_scale=.01, ppo={**standard, **ppo}, provenance=provenance)

    profiles = {}
    for stage in ('static', 'dynamic'):
        latest = read_json(LATEST / f'{stage}_7x7/seed_0/manifest.json')
        profiles[f'7:{stage}'] = profile(latest['config'], f'{stage}7', 10_000_000, 50_000,
                                        f'7x7 latest {stage}')
    static = profiles['7:static']['task']
    for grid, budget, horizon, energy in ((14, 40_000_000, 2000, .25),
                                          (20, 40_000_000, 4000, .1225),
                                          (25, 40_000_000, 6500, .0784)):
        task = dict(static, grid_size=grid, max_steps=horizon, replay_probability=0.,
                    move_energy=[energy] * 2, clean_energy=[2 * energy] * 2,
                    stay_energy=[round(.1 * energy, 8)] * 2)
        profiles[f'{grid}:static'] = profile(task, 'static_large', budget, 1_000_000,
            'Joy energy-scaled retrain (40M budget) with the scattered obstacle layout; the archived 14x14 and 20x20 runs used block layouts.')

    profiles['14:dynamic'] = profile(read_json(DYNAMIC_14 / 'task.json'), 'dynamic14',
                                    40_000_000, 1_000_000, 'Joy Colab 14x14 eval1m (budget raised to 40M)')
    dynamic = profiles['7:dynamic']['task']
    for grid, budget, horizon in ((20, 40_000_000, 4000), (25, 40_000_000, 6500),
                                  (40, 40_000_000, 10000)):
        factor = (7 / grid) ** 2
        cells = grid ** 2 - len(obstacles[grid]) - 1
        task = dict(dynamic, grid_size=grid, max_steps=horizon,
                    dirt_spawn_probability=.01 * 43 / cells)
        for name in ('move_energy', 'clean_energy', 'stay_energy'):
            task[name] = [round(bound * factor, 10) for bound in dynamic[name]]
        profiles[f'{grid}:dynamic'] = profile(task, 'dynamic_inferred', budget, 1_000_000,
            'New benchmark assumption based on 7x7 latest, Joy energy scaling and 50x50 spawn scaling.')

    # Static 40x40 and 50x50 follow the original from-scratch 50x50 baseline (10M, horizon 10,000,
    # 7x7-latest PPO). The warm-start fine-tuning settings are not used because Joy reports that
    # warm-starting did not improve the result. 40x40 has no archived scratch run and reuses this recipe.
    scratch = read_json(SCRATCH_50 / 'task.json')
    for grid in (40, 50):
        profiles[f'{grid}:static'] = profile(dict(scratch, grid_size=grid), 'static_large', 40_000_000,
            1_000_000, 'Original from-scratch 50x50 baseline (archive s1-50x50-discharge1p0-s0-10m, budget raised to 40M)'
            + ('; grid size changed to 40.' if grid == 40 else '.'))
    # The archived 50x50 spawn probability (0.000172414) is 0.01 * 43 / 2494 free cells; keep the same rule
    # for the scattered layout so the expected spawn rate per cleanable cell stays unchanged.
    dynamic50 = dict(read_json(DYNAMIC_50 / 'task.json'),
                     dirt_spawn_probability=.01 * 43 / (50 ** 2 - len(obstacles[50]) - 1))
    profiles['50:dynamic'] = profile(dynamic50, 'dynamic50', 40_000_000, 1_000_000,
        'Joy 50x50 discharge 1.0 archive (budget raised to 40M; scattered layout, spawn probability rescaled to its free cells)')

    # Static 14x14-50x50 reward adjustments (see README): the remaining-dirt penalty uses exponent q=0.5,
    # so the last remaining dirt still weighs on every step, and relocation after battery depletion costs 300,
    # which keeps depletion more expensive than walking back to the dock on the largest grid.
    for grid in GRIDS[1:]:
        entry = profiles[f'{grid}:static']
        assert entry['environment'] == 'static_large'
        entry['task'] = dict(entry['task'], remaining_exponent=.5, relocation_cost=300.)
        if grid in LARGE_ENERGY:
            # 40x40/50x50 originally let one battery cover a whole sweep (0.59/0.92 batteries), so Charge was
            # never needed. The energies below put a minimal sweep at about 1.8 batteries, like 14x14-25x25.
            move, horizon = LARGE_ENERGY[grid]
            entry['task'] = dict(entry['task'], move_energy=[move, move], clean_energy=[2 * move, 2 * move],
                                 stay_energy=[round(.1 * move, 8)] * 2, max_steps=horizon)
            entry['provenance'] += (f' Energy Move/Clean {move}/{2 * move} (a minimal sweep needs about 1.8 batteries),'
                                    f' horizon {horizon}.')
        entry['provenance'] += (' Reward: remaining_exponent 0.5, relocation_cost 300; Stay action removed; '
                                'relocation penalty for every non-Charge action that ends at battery 0 (also at the dock).')
    return profiles, sources, references, obstacles


def make_notebook(algorithm, benchmark_inputs):
    profiles, sources, references, obstacles = benchmark_inputs
    dependency_code = '''import importlib.metadata as metadata
import subprocess
import sys

requirements = {"stable-baselines3": "2.9.2", "sb3-contrib": "2.9.2", "gymnasium": "1.2.0"}
missing = []
for name, version in requirements.items():
    try:
        installed = metadata.version(name)
    except metadata.PackageNotFoundError:
        installed = None
    if installed != version:
        missing.append(f"{name}=={version}")
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
'''
    config_cell = f'''from pathlib import Path

ALGORITHM = {algorithm!r}
GRID = 7  # 7, 14, 20, 25, 40, 50
STAGE = "static"  # static atau dynamic
SEEDS = [0]  # Pilih seed yang sama untuk setiap algoritma yang dibandingkan.
RUN_TAG = "run01"
SMOKE_TEST = False  # True untuk uji 2.048 timestep dan horizon 12.
INITIAL_BATTERY = None  # None memakai profil (100). Static 14-50: (0., 100.) mengundi baterai awal seragam tiap episode.
WORKDIR = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
'''
    data = '\n\n'.join(f'{key} = {pformat(value, width=100, sort_dicts=False)}' for key, value in (
        ('PROFILES', profiles), ('ENVIRONMENT_SOURCES', sources),
        ('ENVIRONMENT_REFERENCES', references), ('OBSTACLES_BY_GRID', obstacles)))
    # These are generated literals so Kaggle can run the notebook without the repo.
    sections = [
        ('intro', nbf.v4.new_markdown_cell(f'# {algorithm} · Benchmark Joy\n\n'
             'Pilih ukuran grid, stage, seed, dan tag. Setiap seed memakai model baru. '
             'Notebook menyimpan manifest, kurva reward, hasil argmax, dan model akhir di `joy_benchmark/`. '
             'Gunakan Kaggle CPU dan pilih **Save & Run All**. Instalasi versi paket memerlukan internet bila versinya berbeda.\n\n'
             'Konfigurasi 20×20, 25×25, dan 40×40 dynamic merupakan baseline baru. Grid 14×14 sampai 50×50 memakai '
             'layout obstacle tersebar (sekitar 7% sel, sel tunggal, seed 2026); 7×7 tetap memakai layout arsip. '
             'Static 14×14 sampai 50×50 memakai enam aksi (tanpa Stay), `remaining_exponent=0.5`, dan '
             '`relocation_cost=300`; setiap aksi selain Charge yang membuat baterai 0 (juga di dock) kena `relocation_cost`. '
             'Detail keputusan dan batas reproduksi ada di `experiments/joy_benchmark/README.md`.')),
        ('dependencies', nbf.v4.new_code_cell(dependency_code)),
        ('settings', nbf.v4.new_code_cell(config_cell)),
        ('embedded-inputs', nbf.v4.new_code_cell(data)),
    ]
    if algorithm == 'SAC':
        sections.append(('sac-discrete', nbf.v4.new_code_cell((HERE / 'discrete_sac.py').read_text(encoding='utf-8'))))
    sections.extend([
        ('runner', nbf.v4.new_code_cell((HERE / 'runner.py').read_text(encoding='utf-8'))),
        ('train', nbf.v4.new_code_cell('''print(json.dumps(profile_for(GRID, STAGE, SMOKE_TEST, INITIAL_BATTERY), indent=2))
output, results = run_selected(ALGORITHM, GRID, STAGE, SEEDS, WORKDIR, RUN_TAG, SMOKE_TEST, INITIAL_BATTERY)
print(f"Output: {output}")
for seed, result in zip(SEEDS, results):
    summary = {key: value for key, value in result["final_argmax"].items() if key != "failed_seeds"}
    print(json.dumps({"seed": seed, "timesteps": result["actual_timesteps"], **summary},
                     indent=2, default=encode_numpy))''')),
    ])
    cells = []
    for key, cell in sections:
        cell.id = key
        cells.append(cell)
    return nbf.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Validate that files match generated notebooks.')
    args = parser.parse_args()
    benchmark_inputs = inputs()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for algorithm in ALGORITHMS:
        notebook = make_notebook(algorithm, benchmark_inputs)
        nbf.validate(notebook)
        body = nbf.writes(notebook) + '\n'
        destination = OUTPUT / f'{algorithm.lower()}.ipynb'
        if args.check:
            if destination.read_text(encoding='utf-8') != body:
                raise ValueError(f'Stale notebook: {destination}')
        else:
            destination.write_text(body, encoding='utf-8', newline='\n')
        print(destination.relative_to(EXPERIMENTS.parent))


if __name__ == '__main__':
    main()
