"""Build standalone Kaggle notebooks using environment code and configs from the archive."""

import argparse
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from pprint import pformat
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
    sources = {key: environment_source(path, extend_grid=key == 'static_large')
               for key, path in paths.items()}
    vector14 = DYNAMIC_14.parent / 's2-14x14-s3-spawn_vector-20m/train.py'
    sources['dynamic_inferred'] = environment_source(vector14, extend_grid=True)
    references = {key: path.relative_to(EXPERIMENTS.parent).as_posix() for key, path in paths.items()}
    references['dynamic_inferred'] = vector14.relative_to(EXPERIMENTS.parent).as_posix()

    # Read Joy's 20 obstacle positions directly from the 14x14 Colab runner.
    tree = ast.parse(paths['dynamic14'].read_text(encoding='utf-8'))
    layout = next(node.value for node in ast.walk(tree) if isinstance(node, ast.Assign)
                  and any(isinstance(target, ast.Attribute) and target.attr == 'obstacles'
                          for target in node.targets))
    small_layout = tuple(sorted(ast.literal_eval(layout.orelse.body)))
    layout14 = tuple(sorted(ast.literal_eval(layout.orelse.orelse)))
    # Joy's 14x14 and 20x20 runs map each 7x7 obstacle cell to the matching block of the larger grid
    # (area-preserving partition, see experiments/prepare_stage1_20x20_numpy_3seed.py).
    # 25x25 extends the same rule; no archived run exists for it.
    def block_layout(grid):
        return tuple(sorted((row, column) for r, c in small_layout
                            for row in range((r - 1) * grid // 7 + 1, r * grid // 7 + 1)
                            for column in range((c - 1) * grid // 7 + 1, c * grid // 7 + 1)))

    assert block_layout(14) == layout14
    obstacles = {grid: block_layout(grid) if grid in (14, 20, 25) else small_layout for grid in GRIDS}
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
            'Joy energy-scaled retrain: 14x14 and 20x20 follow archived 40M runs; 25x25 uses 40M and the same layout rule.')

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
    profiles['50:dynamic'] = profile(read_json(DYNAMIC_50 / 'task.json'), 'dynamic50',
                                    40_000_000, 1_000_000, 'Joy 50x50 discharge 1.0 archive (budget raised to 40M)')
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
             'Konfigurasi 20×20, 25×25, dan 40×40 dynamic merupakan baseline baru. Layout 14×14, 20×20, dan 25×25 '
             'memakai aturan blok area-preserving Joy; run 25×25 tidak ada di arsip. '
             'Detail keputusan dan batas reproduksi ada di `experiments/joy_benchmark/README.md`.')),
        ('dependencies', nbf.v4.new_code_cell(dependency_code)),
        ('settings', nbf.v4.new_code_cell(config_cell)),
        ('embedded-inputs', nbf.v4.new_code_cell(data)),
    ]
    if algorithm == 'SAC':
        sections.append(('sac-discrete', nbf.v4.new_code_cell((HERE / 'discrete_sac.py').read_text(encoding='utf-8'))))
    sections.extend([
        ('runner', nbf.v4.new_code_cell((HERE / 'runner.py').read_text(encoding='utf-8'))),
        ('train', nbf.v4.new_code_cell('''print(json.dumps(profile_for(GRID, STAGE, SMOKE_TEST), indent=2))
output, results = run_selected(ALGORITHM, GRID, STAGE, SEEDS, WORKDIR, RUN_TAG, SMOKE_TEST)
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
