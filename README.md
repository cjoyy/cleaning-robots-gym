# Cleaning Robots Gym

Cleaning Robots Gym is a [Gymnasium](https://gymnasium.farama.org/) environment
for training and evaluating cleaning robot policies. The robot navigates a
partially observed grid, cleans dirt, and returns to its dock to charge.
Movement and dirt accumulation can be stochastic.

Use this README to install and customize the environment. Read the
[benchmark appendix](docs/benchmark-appendix.md) for the static controls,
dynamic results, and evaluation protocol.

## Install

From this source directory, with Python 3.10 or newer:

```bash
python -m pip install .
python -m cleaning_robots_gym --render-mode ansi --steps 5 --seed 42
```

The base installation supports headless training and text rendering. Use
`python -m pip install ".[render]"` for graphical rendering, `".[video]"`
for Gymnasium video recording, or `".[research]"` for Stable-Baselines3 and
the other research dependencies. The optional `cleaning-robots-viewer` command
also requires Tkinter.

## Use with Gymnasium

```python
import gymnasium as gym
from cleaning_robots_gym import ENV_ID

with gym.make(ENV_ID) as env:
    obs, info = env.reset(seed=42)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

Importing the package registers `CleaningRobots-v0` and `CleaningRobots-v1`.
The original `CleaningRobots-v0` environment
uses a fixed 7×7 map and a 500-step horizon. Actions are indexed as North (0),
South (1), East (2), West (3), Stay (4), Clean (5), and Charge (6).
Observations are 14 float32 values: normalized row and column, battery level,
nine local cell statuses, and two quantized dock offsets. Read
`env.observation_space` for the bounds implied by the chosen configuration.
Use `terminated or truncated` to detect the end of an episode.

## Configure a training scenario

Run [examples/custom_layout.py](examples/custom_layout.py) for a complete
seeded rollout. Use the configuration dictionary with either
`gym.make(ENV_ID, config=config)` or `CleaningRobotEnv(config=config)`.

```python
from cleaning_robots_gym import CleaningRobotEnv

config = {
    "grid_rows": 4,
    "grid_cols": 6,
    "dock_position": (1, 2),
    "obstacle": {"mode": "fixed", "positions": [(2, 3), (3, 4)]},
    "p_move": 0.95,
    "initial_battery": 100,
    "dirt_dynamics": {"rho0": 0.04, "rho1": 0.02, "rho2": 0.01},
    "max_steps": 300,
}

env = CleaningRobotEnv(config=config)
```

Coordinates are **1-based (row, column)** from the top-left. See the
[configuration reference](docs/configuration.md) for random layouts,
continuous dirt, YAML, and seed and horizon settings.

For example, after installing the research extra:

```python
from stable_baselines3 import PPO

# Use the same config when creating an evaluation environment.
with CleaningRobotEnv(config=config) as env:
    PPO("MlpPolicy", env, seed=42).learn(total_timesteps=10_000)
```

## Run the paper benchmark

Use `CleaningRobots-v1` for the benchmark simulator. It supports
`scenario="static"` and `scenario="dynamic"`, with presets for grids of
7, 14, 20, 25, 40, and 50 cells per side.

```python
import gymnasium as gym
import cleaning_robots_gym

with gym.make("CleaningRobots-v1", scenario="dynamic", grid_size=14) as env:
    observation, info = env.reset(seed=2026)
    observation, reward, terminated, truncated, info = env.step(4)  # Clean
```

The benchmark uses actions **North, South, East, West, Clean, Charge, Stay**
at indices 0–6 and a 14-feature observation in `[-1, 1]`. Both presets sample
the initial battery level uniformly from 0 to 100 and reuse a fixed initial dirt map.
Keep the environment ID with saved policies because the action indices for
Clean, Charge, and Stay differ between `v0` and `v1`.
Static uses deterministic movement, fixed energy use, and no dirt growth.
Dynamic adds slip, battery-level-dependent noisy consumption, tapered
charging, and new dirt events. The environment returns raw rewards. Apply
the experiment's 0.01 multiplier separately when reproducing training.

Pass a `config` dictionary to override task settings. For example, set
`config={"docks": [(1, 2)], "obstacles": [(2, 3), (3, 4)], "spawn_events_per_step": 0.3}`
to set a custom layout and dirt rate.
Coordinates are 1-based `(row, column)`. See the
[benchmark configuration reference](docs/configuration.md#paper-benchmark)
for preset settings and other overrides.
`CleaningRobots-v1` is headless. Use the rendering example below with
`CleaningRobots-v0`.

## Rendering

Use `render_mode="rgb_array"` to capture frames or `render_mode="human"`
to open the live display after installing `".[render]"`.

![Cleaning Robots Gym grid with the robot, dock, obstacles, and rollout status](docs/media/cleaning-robots-v0.png)

## Repository layout

- `cleaning_robots_gym/envs/` contains the MDP, environment defaults, and renderer.
- `cleaning_robots_gym/utils/` contains configuration and layout validation.
- `cleaning_robots_gym/wrappers/` contains training adapters.
- [`examples/`](examples/) shows how to customize and run the installed environment.
- [`docs/`](docs/configuration.md) documents configuration and the release process.
- `scripts/tools/` contains package checks and recording utilities.

The experiment notebooks, raw results, and checkpoints are kept in the
research archive. See the [benchmark appendix](docs/benchmark-appendix.md)
for the evaluation settings.

[MIT License](LICENSE)
