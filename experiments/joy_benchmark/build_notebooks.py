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


def relocation_with_small_charge(code):
    """Relocate after every non-Charge action that leaves the battery at zero; restart with a small charge.

    Paper rule: relocation when the battery is 0 and the robot is away from the dock. Here the
    position condition is dropped: any action except Charge (moves, blocked moves, Clean and Stay) that ends
    with battery 0 sends the robot to the dock, charges ``relocation_battery`` (5% in the static 14-50 profiles)
    and costs ``relocation_cost``. A robot with an empty battery cannot act, so it is not left at 0:
    a small charge lets it choose Charge, but it is not refilled, so depletion never replaces charging.
    Charge raises the battery above 0 at the dock, so it is never penalised.
    """
    edits = [('    relocation_cost: float = 60.\n', '    relocation_cost: float = 60.\n    relocation_battery: float = 0.  # battery after a relocation (rescued robot)\n'),
             ("        if c.reward_mode not in ('progress','remaining'):\n",
              "        if not 0 <= c.relocation_battery <= c.capacity:\n"
              "            raise ValueError('relocation_battery must be within [0, capacity]')\n"
              "        if c.reward_mode not in ('progress','remaining'):\n"),
             ('depleted = self.battery==0 and self.pos!=self.dock',
              'depleted = self.battery==0 and a!=5  # any non-Charge action that ends at battery 0'),
             ('        if depleted:\n            self.pos = self.dock\n',
              '        if depleted:\n            self.pos = self.dock\n'
              '            self.battery = float(c.relocation_battery)  # rescued robot restarts with a small charge\n')]
    for old, new in edits:
        assert code.count(old) == 1, old
        code = code.replace(old, new)
    return code


# Dynamic 14x14-50x50 (issue 16): failure probability of a valid move, dirt events per step over the whole grid.
SLIP_PROBABILITY, SPAWN_EVENTS_PER_STEP = .2, .18


def dynamic_transitions(code):
    """Turn the static source into the dynamic one: slip, noisy state-of-charge dependent consumption,
    CC-CV charging and exogenous dirt. Observation, reward definition and relocation rule are unchanged.

    ``movement_success_probability`` is the chance that a valid move happens (otherwise the robot stays).
    After the action every cleanable cell is hit with probability ``spawn_events_per_step / cells``; a hit adds
    ``weight(category) * U(0, spawn_max)`` dirt, capped at ``dmax``.
    """
    edits = [
        ('    near_clean_fraction: float = .05',
         '    consumption_noise: float = .05  # consumption is multiplied by U(1-noise, 1+noise)\n'
         '    discharge_rise: float = .25  # multiplier grows linearly from 1 (full) to 1+rise (empty)\n'
         '    charge_taper_start: float = .8  # constant-current charging up to this state of charge\n'
         '    charge_taper_floor: float = .3  # charge gain at 100%, as a fraction of charge_gain\n'
         '    spawn_events_per_step: float = .18\n'
         '    spawn_max: float = 1.\n'
         '    near_clean_fraction: float = .05'),
        ('if (c.dmax != 3 or c.movement_success_probability != 1 or\n'
         '                c.dirt_increment != (0.,0.) and list(c.dirt_increment) != [0.,0.]):\n'
         "            raise ValueError('Static variant requires Dmax=3, movement success=1 and no growth')",
         'if c.dmax != 3 or list(c.dirt_increment) != [0.,0.]:\n'
         "            raise ValueError('This variant requires Dmax=3 and uses spawn_max instead of dirt_increment')\n"
         '        if not (0 <= c.consumption_noise < 1 and c.discharge_rise >= 0 and 0 < c.charge_taper_start < 1\n'
         '                and 0 <= c.charge_taper_floor <= 1 and c.spawn_events_per_step >= 0 and c.spawn_max >= 0):\n'
         "            raise ValueError('Invalid dynamic settings')"),
        ('        before = float(self.dirt.data.sum())\n',
         '        before = float(self.dirt.data.sum())\n'
         '        if a != 5:  # consumption multiplier of this step, from the battery before the action\n'
         '            discharge_factor *= ((1.+c.discharge_rise*(1.-self.battery/c.capacity))\n'
         '                                 * self.np_random.uniform(1.-c.consumption_noise, 1.+c.consumption_noise))\n'),
        ('            if not blocked:\n                self.pos = target\n',
         '            if not blocked:\n'
         '                slipped = self.np_random.random() >= c.movement_success_probability\n'
         '                if not slipped:\n'
         '                    self.pos = target\n'),
        ('                self.battery = min(c.capacity,self.battery+float(c.charge_gain[0]))\n',
         '                above = max(0., self.battery/c.capacity-c.charge_taper_start)/(1.-c.charge_taper_start)\n'
         '                gain = float(c.charge_gain[0])*(1.-(1.-c.charge_taper_floor)*above)\n'
         '                self.battery = min(c.capacity,self.battery+gain)\n'),
        ('        # Static Stage 1: no growth and no transition RNG draws.\n        exogenous = 0.\n',
         '        exogenous = 0.\n'
         '        dirt = self.dirt.data\n'
         '        hit = np.flatnonzero(self.np_random.random(dirt.size) < c.spawn_events_per_step/dirt.size)\n'
         '        if hit.size:\n'
         '            old = dirt[hit]\n'
         '            weight = np.asarray(c.dirt_weights)[np.where(old == 0, 0, np.where(old < .4*c.dmax, 1,\n'
         '                                                np.where(old < .8*c.dmax, 2, 3)))]\n'
         '            new = np.minimum(old+weight*self.np_random.random(hit.size)*c.spawn_max, c.dmax)\n'
         '            exogenous = float((new-old).sum())\n'
         '            dirt[hit] = new\n'),
        ('self.steps_since_clean = 0 if after < before', 'self.steps_since_clean = 0 if removed > 0'),
    ]
    for old, new in edits:
        assert code.count(old) == 1, old
        code = code.replace(old, new)
    return code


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
        'static_large': STATIC_50 / 'train.py',
    }
    sources = {key: environment_source(path, extend_grid=key == 'static_large')
               for key, path in paths.items()}
    # static_large is used only by the static 14x14-50x50 profiles.
    sources['static_large'] = relocation_with_small_charge(sources['static_large'])
    compile(sources['static_large'], 'static_large', 'exec')
    sources['dynamic_large'] = dynamic_transitions(sources['static_large'])
    compile(sources['dynamic_large'], 'dynamic_large', 'exec')
    references = {key: path.relative_to(EXPERIMENTS.parent).as_posix() for key, path in paths.items()}
    references['dynamic_large'] = references['static_large']

    # Read Joy's 20 obstacle positions directly from the 14x14 Colab runner.
    colab14 = DYNAMIC_14 / 'train.py'
    tree = ast.parse(colab14.read_text(encoding='utf-8'))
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

    # Static 40x40 and 50x50 follow the original from-scratch 50x50 baseline (10M, horizon 10,000,
    # 7x7-latest PPO). The warm-start fine-tuning settings are not used because Joy reports that
    # warm-starting did not improve the result. 40x40 has no archived scratch run and reuses this recipe.
    scratch = read_json(SCRATCH_50 / 'task.json')
    for grid in (40, 50):
        profiles[f'{grid}:static'] = profile(dict(scratch, grid_size=grid), 'static_large', 40_000_000,
            1_000_000, 'Original from-scratch 50x50 baseline (archive s1-50x50-discharge1p0-s0-10m, budget raised to 40M)'
            + ('; grid size changed to 40.' if grid == 40 else '.'))
    # Static 14x14-50x50 reward adjustments (see README): the remaining-dirt penalty uses exponent q=0.5,
    # so the last remaining dirt still weighs on every step, and relocation after battery depletion costs 300,
    # which keeps depletion more expensive than walking back to the dock on the largest grid.
    for grid in GRIDS[1:]:
        entry = profiles[f'{grid}:static']
        assert entry['environment'] == 'static_large'
        entry['task'] = dict(entry['task'], remaining_exponent=.5, relocation_cost=300., relocation_battery=5.)
        if grid in LARGE_ENERGY:
            # 40x40/50x50 originally let one battery cover a whole sweep (0.59/0.92 batteries), so Charge was
            # never needed. The energies below put a minimal sweep at about 1.8 batteries, like 14x14-25x25.
            move, horizon = LARGE_ENERGY[grid]
            entry['task'] = dict(entry['task'], move_energy=[move, move], clean_energy=[2 * move, 2 * move],
                                 stay_energy=[round(.1 * move, 8)] * 2, max_steps=horizon)
            entry['provenance'] += (f' Energy Move/Clean {move}/{2 * move} (a minimal sweep needs about 1.8 batteries),'
                                    f' horizon {horizon}.')
        entry['provenance'] += (' Reward: remaining_exponent 0.5, relocation_cost 300; seven actions (Stay kept); '
                                'every non-Charge action that ends at battery 0 relocates the robot to the dock with 5% battery '
                                'and pays relocation_cost.')

    # 7x7 uses the same final setup as the larger grids (archived 7x7 layout, energy, horizon and 10M budget).
    entry = profiles['7:static']
    entry.update(environment='static_large', eval_interval=1_000_000)
    entry['task'] = dict(entry['task'], remaining_exponent=.5, relocation_cost=300., relocation_battery=5.,
                         replay_probability=0., initial_battery=[0., 100.])
    entry['provenance'] = ('7x7 task of the archived latest static run with the final 14x14-50x50 setup: seven actions '
                           '(Stay), remaining_exponent 0.5, relocation_cost 300, relocation with 5% battery, initial '
                           'battery uniform 0-100.')

    # Dynamic 7x7-50x50: the static profile of the same grid (map, horizon, reward, hyperparameters, budget)
    # with the stochastic transitions of dynamic_transitions.
    for grid in GRIDS:
        task = dict(profiles[f'{grid}:static']['task'], movement_success_probability=1. - SLIP_PROBABILITY,
                    consumption_noise=.05, discharge_rise=.25, charge_taper_start=.8, charge_taper_floor=.3,
                    spawn_events_per_step=SPAWN_EVENTS_PER_STEP, spawn_max=1., relocation_cost=1000.,
                    initial_battery=[0., 100.])
        for name in ('move_energy', 'clean_energy', 'stay_energy'):
            task[name] = [round(bound / 1.116, 8) for bound in task[name]]
        profiles[f'{grid}:dynamic'] = profile(task, 'dynamic_large', profiles[f'{grid}:static']['timesteps'], 1_000_000,
            f'Dynamic (issue 16) from the static {grid}x{grid} profile: slip {SLIP_PROBABILITY}, '
            f'{SPAWN_EVENTS_PER_STEP} dirt events per step, noisy consumption (energy / 1.116), CC-CV charging, '
            'relocation_cost 1000, initial battery uniform 0-100.', validation=5, final=20)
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
INITIAL_BATTERY = None  # None memakai profil (100). Grid 14-50: (0., 100.) mengundi baterai awal seragam tiap episode.
STOP_AT = None  # Hentikan di timestep ini (mis. 20_000_000); jadwal tetap memakai budget penuh. SAC juga menyimpan resume_state.pt.
RESUME_DIR = None  # SAC, PPO, TRPO: folder seed bagian pertama (SAC: resume_state.pt; PPO/TRPO: last_model.zip) untuk lanjut.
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
             'Dynamic 7×7 sampai 50×50 memakai profil static grid yang sama ditambah slip 0,2, 0,18 kejadian dirt baru per '
             'langkah, konsumsi baterai stokastik, pengisian CC-CV, `relocation_cost=1000`, dan baterai awal acak 0–100. '
             'Grid 14×14 sampai 50×50 memakai '
             'layout obstacle tersebar (sekitar 7% sel, sel tunggal, seed 2026); 7×7 tetap memakai layout arsip. '
             'Static 7×7 sampai 50×50 memakai tujuh aksi (termasuk Stay), `remaining_exponent=0.5`, dan '
             '`relocation_cost=300`; setiap aksi selain Charge yang membuat baterai 0 (juga di dock) memindahkan robot ke dock '
             'dengan baterai `relocation_battery=5` dan kena `relocation_cost`. '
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
output, results = run_selected(ALGORITHM, GRID, STAGE, SEEDS, WORKDIR, RUN_TAG, SMOKE_TEST, INITIAL_BATTERY, STOP_AT, RESUME_DIR)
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
