# Cleaning Robots Gym

Cleaning Robots Gym is a [Gymnasium](https://gymnasium.farama.org/) environment
for training and evaluating robot vacuum policies. The robot navigates a
partially observed grid, cleans dirt, and returns to its dock to charge.
Movement and dirt accumulation can be stochastic.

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

Importing the package registers `CleaningRobots-v0`. The default environment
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
- `scripts/` contains repository tools and research utilities.
- `experiments/` contains standalone research runs, results, and checkpoint artifacts.

`CleaningRobots-v0` is the configurable package environment. Replaying
manuscript results requires the matching experiment snapshot, configuration,
and checkpoint for each run.

[MIT License](LICENSE)
