"""Generate the single configurable notebook (all algorithms, every experimental variable).

    ..\\..\\.venv\\Scripts\\python.exe build_single_notebook.py [--check]

It reuses runner.py and discrete_sac.py of the five benchmark notebooks and configurable_env.py.
"""
import argparse
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parent / 'kaggle' / 'joy_benchmark'

INTRO = """# Cleaning robot: satu notebook untuk semua percobaan

Semua variabel ada di sel **Pengaturan**: algoritma, ukuran grid, obstacle, dock, dirt, gerak, baterai, dan reward.
Nilai bawaan = setup dirt dinamis yang dipakai di paper. `None` berarti "pakai nilai paper untuk ukuran grid ini".

Kasus deterministik (static) adalah kasus khusus: `SPAWN_EVENTS_PER_STEP = 0`, `MOVE_SUCCESS = 1`,
`CONSUMPTION_NOISE = 0`, `DISCHARGE_RISE = 0`, `CHARGE_TAPER_FLOOR = 1`, `ENERGY_DIVISOR = 1`, `RELOCATION_COST = 300`.

Gunakan Kaggle CPU lalu **Save & Run All**."""

SETTINGS = '''from pathlib import Path

# ---- Percobaan ----
ALGORITHM = 'PPO'          # 'PPO', 'TRPO', 'A2C', 'DQN', 'SAC'
SEEDS = [0]
TIMESTEPS = None           # None: 10 juta untuk grid <= 7, selain itu 40 juta
RUN_TAG = "run01"
SMOKE_TEST = False         # True: uji cepat 2.048 timestep, horizon 12
STOP_AT = None             # berhenti lebih awal; SAC juga menyimpan resume_state.pt
RESUME_DIR = None          # folder seed bagian pertama untuk dilanjutkan (SAC, PPO, TRPO)

# ---- Peta ----
GRID_SIZE = 14             # N x N, bebas
OBSTACLES = 'paper'        # 'paper', jumlah obstacle acak (mis. 30), atau daftar [(baris, kolom), ...]
OBSTACLE_PLACEMENT = 'spread'   # untuk jumlah acak: 'spread' (tidak bersentuhan) atau 'uniform' (bebas)
RESAMPLE_OBSTACLES = False      # True: posisi obstacle diacak ulang tiap episode
DOCKS = [(1, 1)]           # daftar posisi dock, atau jumlah dock acak (mis. 2)
RESAMPLE_DOCKS = False          # True: posisi dock diacak ulang tiap episode
LAYOUT_SEED = 2026         # menentukan obstacle/dock acak
START_POSITION = 'dock'    # posisi awal robot: 'dock' (dock pertama), 'random' (sel bebas acak), atau (baris, kolom)
DOCK_LEVELS = None         # ketelitian jarak relatif ke dock: 1 (arah saja) ... GRID_SIZE-1, atau 'exact' (None: 3)
HORIZON = None             # panjang episode
END_WHEN_CLEAN = False          # True: episode selesai begitu bersih; selain itu hanya dipotong di HORIZON

# ---- Dirt ----
MAP_SEED = 2026
RESAMPLE_DIRT = False      # True: dirt awal diacak ulang tiap episode
DIRT_LEVELS = 3            # level dirt tertinggi
INITIAL_DIRT_PROBS = (0.45, 0.25, 0.20, 0.10)   # peluang level 0 ... DIRT_LEVELS (DIRT_LEVELS + 1 angka)
CLEAN_POWER = 1.0          # level dirt yang hilang sekali Clean
SPAWN_EVENTS_PER_STEP = 0.18                    # kejadian dirt baru per langkah, seluruh grid (0 = tidak ada)
SPAWN_MAX = 1.0
DIRT_WEIGHTS = (1.0, 0.6, 0.3, 0.0)             # besar dirt baru pada sel bersih / rendah / sedang / tinggi
DIRT_HOTSPOTS = []         # area yang lebih cepat kotor: [(baris1, kolom1, baris2, kolom2, kali), ...]

# ---- Gerak dan baterai ----
MOVE_SUCCESS = 0.8         # 1 = tidak pernah slip
CAPACITY = 100.0
INITIAL_BATTERY = (0.0, 100.0)   # diundi seragam tiap episode
MOVE_ENERGY = None         # None: nilai paper / ENERGY_DIVISOR
CLEAN_ENERGY = None        # None: 2 x move
STAY_ENERGY = None         # None: 0,1 x move
ENERGY_DIVISOR = 1.116     # kompensasi konsumsi tambahan baterai stokastik (1 untuk deterministik)
CHARGE_GAIN = 5.0
CONSUMPTION_NOISE = 0.05
DISCHARGE_RISE = 0.25
CHARGE_TAPER_START = 0.8
CHARGE_TAPER_FLOOR = 0.3   # 1 = kecepatan charge tetap
RELOCATION_BATTERY = 5.0

# ---- Reward ----
ALPHA_GLOBAL = 20.0
REMAINING_EXPONENT = 0.5
ALPHA_CLEAN = 15.0
MOVE_COST = 0.005
BLOCKED_MOVE_PENALTY = 0.0
STAY_COST = 0.0
CLEAN_COST = 0.1
WASTE_PENALTY = 2.0
DOCK_CLEAN_PENALTY = 2.0
CHARGE_COST = 0.05
FULL_CHARGE_PENALTY = 2.0
AWAY_CHARGE_PENALTY = 5.0
RELOCATION_COST = 1000.0

# ---- PPO (algoritma lain memakai pengaturan di runner) ----
PPO_SETTINGS = dict(n_steps=256, batch_size=256, n_epochs=4, clip_range=0.1, target_kl=0.01,
                    max_grad_norm=0.5, gamma=0.995, gae_lambda=0.995, vf_coef=0.5,
                    learning_rate=1e-4, final_learning_rate=1e-6, ent_coef=0.03, final_ent_coef=0.003)

WORKDIR = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
'''

SETUP = '''import importlib
import json
import sys

sys.path.insert(0, str(Path.cwd()))
import configurable_env
importlib.reload(configurable_env)

TASK = configurable_env.make_task(
    GRID_SIZE, energy_divisor=ENERGY_DIVISOR, obstacles=OBSTACLES, obstacle_placement=OBSTACLE_PLACEMENT,
    docks=DOCKS, resample_obstacles=RESAMPLE_OBSTACLES, resample_docks=RESAMPLE_DOCKS, layout_seed=LAYOUT_SEED,
    dock_levels=DOCK_LEVELS, max_steps=HORIZON, map_seed=MAP_SEED, initial_dirt_probs=INITIAL_DIRT_PROBS,
    spawn_events_per_step=SPAWN_EVENTS_PER_STEP, spawn_max=SPAWN_MAX, dirt_weights=DIRT_WEIGHTS,
    movement_success_probability=MOVE_SUCCESS, capacity=CAPACITY, initial_battery=INITIAL_BATTERY,
    move_energy=MOVE_ENERGY, clean_energy=CLEAN_ENERGY, stay_energy=STAY_ENERGY, charge_gain=CHARGE_GAIN,
    consumption_noise=CONSUMPTION_NOISE, discharge_rise=DISCHARGE_RISE, charge_taper_start=CHARGE_TAPER_START,
    charge_taper_floor=CHARGE_TAPER_FLOOR, relocation_battery=RELOCATION_BATTERY, alpha_global=ALPHA_GLOBAL,
    remaining_exponent=REMAINING_EXPONENT, alpha_clean=ALPHA_CLEAN, move_cost=MOVE_COST,
    blocked_move_penalty=BLOCKED_MOVE_PENALTY, stay_cost=STAY_COST, clean_cost=CLEAN_COST,
    waste_penalty=WASTE_PENALTY, dock_clean_penalty=DOCK_CLEAN_PENALTY, charge_cost=CHARGE_COST,
    full_charge_penalty=FULL_CHARGE_PENALTY, away_charge_penalty=AWAY_CHARGE_PENALTY,
    relocation_cost=RELOCATION_COST, start_position=START_POSITION, end_when_clean=END_WHEN_CLEAN,
    resample_dirt=RESAMPLE_DIRT, dmax=DIRT_LEVELS,
    clean_power=CLEAN_POWER, dirt_hotspots=DIRT_HOTSPOTS)

DETERMINISTIC = (SPAWN_EVENTS_PER_STEP == 0 and MOVE_SUCCESS == 1 and CONSUMPTION_NOISE == 0
                 and DISCHARGE_RISE == 0 and CHARGE_TAPER_FLOOR == 1 and START_POSITION != 'random'
                 and not (RESAMPLE_DIRT or RESAMPLE_OBSTACLES or RESAMPLE_DOCKS))
STAGE = 'static' if DETERMINISTIC else 'dynamic'   # nama folder output
GRID = GRID_SIZE
PROFILES = {f'{GRID}:{STAGE}': dict(
    task=TASK, environment='configurable', timesteps=TIMESTEPS or (10_000_000 if GRID <= 7 else 40_000_000),
    eval_interval=1_000_000, validation_episodes=5, final_episodes=20, n_envs=8,
    checkpoint_interval=10_000_000, reward_scale=0.01, ppo=PPO_SETTINGS, provenance='configurable notebook')}
ENVIRONMENT_SOURCES = {'configurable': Path('configurable_env.py').read_text(encoding='utf-8')}
ENVIRONMENT_REFERENCES = {'configurable': 'experiments/joy_benchmark/configurable_env.py'}
OBSTACLES_BY_GRID = {}

preview = configurable_env.StandaloneCleaningRobotEnv(configurable_env.TaskConfig(**TASK))
print(json.dumps(TASK, indent=2))
print(f'{len(preview.cleanable_cells)} sel bisa dibersihkan, {len(preview.obstacles)} obstacle, '
      f'dock di {preview.docks}, start di {"sel acak" if START_POSITION == "random" else preview.start}')
for row in range(1, GRID + 1):
    print(' '.join('S' if (row, col) == preview.start != preview.dock and START_POSITION != 'random' else
                   'D' if (row, col) in preview.docks else '#' if (row, col) in preview.obstacles else '.'
                   for col in range(1, GRID + 1)))'''

TRAIN = '''output, results = run_selected(ALGORITHM, GRID, STAGE, SEEDS, WORKDIR, RUN_TAG, SMOKE_TEST, None, STOP_AT, RESUME_DIR)
print(f"Output: {output}")
for seed, result in zip(SEEDS, results):
    summary = {key: value for key, value in result["final_argmax"].items() if key != "failed_seeds"}
    print(json.dumps({"seed": seed, "timesteps": result["actual_timesteps"], **summary},
                     indent=2, default=encode_numpy))'''


def read(name):
    return (HERE / name).read_text(encoding='utf-8')


def make_notebook():
    dependencies = next(cell.source for cell in nbf.read(OUTPUT / 'sac.ipynb', 4).cells if cell.id == 'dependencies')
    sections = [
        ('intro', nbf.v4.new_markdown_cell(INTRO)),
        ('dependencies', nbf.v4.new_code_cell(dependencies)),
        ('settings', nbf.v4.new_code_cell(SETTINGS)),
        ('environment', nbf.v4.new_code_cell('%%writefile configurable_env.py\n' + read('configurable_env.py'))),
        ('setup', nbf.v4.new_code_cell(SETUP)),
        ('sac-discrete', nbf.v4.new_code_cell(read('discrete_sac.py'))),
        ('runner', nbf.v4.new_code_cell(read('runner.py'))),
        ('train', nbf.v4.new_code_cell(TRAIN)),
    ]
    cells = []
    for key, cell in sections:
        cell.id = key
        cells.append(cell)
    return nbf.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Validate that the file matches the sources.')
    args = parser.parse_args()
    notebook = make_notebook()
    nbf.validate(notebook)
    body = nbf.writes(notebook) + '\n'
    destination = OUTPUT / 'cleaning_robot.ipynb'
    if args.check:
        if destination.read_text(encoding='utf-8') != body:
            raise ValueError(f'Stale notebook: {destination}')
    else:
        destination.write_text(body, encoding='utf-8', newline='\n')
    print(destination)


if __name__ == '__main__':
    main()
