# Environment configuration

Use the [desktop viewer guide](../README.md#try-the-desktop-viewer) to try
a layout and save its settings as JSON. The **Dynamics** dialog edits the
move success probability and dirt growth for the current mode. **Save config**
stores the full setup and seed so you can reload it or pass it to the
[rollout example](../examples/custom_layout.py) with `--config scenario.json`.

For `CleaningRobots-v0`, pass a configuration dictionary to `CleaningRobotEnv(config=config)` or
`gym.make(ENV_ID, config=config)`. The
[custom layout example](../examples/custom_layout.py) shows a complete rollout.

Coordinates are **1-based (row, column)**, measured from the top-left. The
dock must be free, obstacles must be unique, and every free cell must be
reachable from the dock. When changing the grid dimensions, provide an
obstacle layout for the new dimensions.

| Setting | Configuration |
| --- | --- |
| Fixed map | `"obstacle": {"mode": "fixed", "positions": [(2, 3)]}` |
| Empty map | `"obstacle": {"mode": "fixed", "positions": []}` |
| Random connected map at reset | `"obstacle": {"mode": "random", "count": 4}` |
| Sample from connected layouts | `"obstacle": {"mode": "sampled", "count": 1, "layouts": [[(2, 3)], [(3, 2)]]}` |
| Random dock at reset | `"dock": {"mode": "random", "positions": [(1, 1), (1, 2)]}`. Omit `positions` to consider all cells. For fixed or sampled obstacle layouts, the base `dock_position` must also be free in each layout. |
| Deterministic movement | `"p_move": 1.0` |
| Discrete dirt accumulation | `dirt_dynamics.rho0`, `rho1`, and `rho2` are per-cell, per-step probabilities of increasing dirt by one unit from levels 0, 1, and 2. Level 3 is saturated. |
| Disable dirt accumulation | `"dirt_dynamic": False` |
| Continuous dirt | `"dirt_mode": "continuous"`. Use `dmax`, `dirt_increment_mean`, and `clean_amount` to set the cap, mean exponential increment before level-dependent weighting, and amount cleaned per action. |
| Battery and rewards | Set `battery_capacity`, `charge_amount`, or selected keys under `rewards`. |

Use `load_env_config()` for a fresh copy of the defaults or
`load_env_config(config_path="scenario.yaml")` to load a YAML mapping. Passing
that mapping as `config` overlays the built-in defaults. The constructor also
accepts `config_path` directly for an existing standalone YAML configuration.

Call `reset(seed=...)` to reproduce a scenario and its stochastic transitions
for a fixed action sequence. Set `env.action_space.seed(...)` separately when
sampling actions. For a custom horizon with `gym.make`, pass the same value as
both `config["max_steps"]` and `max_episode_steps` so Gymnasium's time limit
agrees with the environment.

| Environment | Actions at indices 0 through 6 |
| --- | --- |
| `CleaningRobots-v0` | North, South, East, West, Stay, Clean, Charge |
| `CleaningRobots-v1` | North, South, East, West, Clean, Charge, Stay |

## Train on a saved viewer configuration

Install the research extra with `python -m pip install ".[research]"`. Save a
layout as `scenario.json` in the viewer. The script below trains a small PPO
model using the same environment and seed. The observation wrapper matches
the desktop viewer's Stable-Baselines3 checkpoint format.

```python
import json
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import PPO

from cleaning_robots_gym import ENV_ID
from cleaning_robots_gym.wrappers import NormalizedBoxObservation

saved = json.loads(Path("scenario.json").read_text(encoding="utf-8"))
config = saved["config"]

with gym.make(ENV_ID, config=config, max_episode_steps=config["max_steps"]) as env:
    model = PPO("MlpPolicy", NormalizedBoxObservation(env), seed=saved["seed"], device="cpu")
    model.learn(total_timesteps=10_000)
    model.save("ppo-scenario")
```

To inspect the learned policy, run
`cleaning-robots-viewer --algorithm ppo --model ppo-scenario.zip`, then use
**Load config** to open `scenario.json` before pressing **Play**. To compare
two training settings, train each configuration separately and evaluate them
with the same set of evaluation seeds.

## Paper benchmark

Construct `CleaningRobots-v1` with `scenario="static"` or
`scenario="dynamic"`. Both scenarios use the paper layout and horizon
for the selected `grid_size`. For both, the initial map seed is 2026,
initial battery is uniform on [0, 100], and depletion after a non-Charge
action returns the robot to a dock with a battery level of 5. The remaining
dirt penalty has exponent 0.5.

| Grid | Horizon | Static Move energy |
| --- | ---: | ---: |
| 7 × 7 | 500 | 1 |
| 14 × 14 | 2,000 | 0.25 |
| 20 × 20 | 4,000 | 0.1225 |
| 25 × 25 | 6,500 | 0.0784 |
| 40 × 40 | 10,000 | 0.03 |
| 50 × 50 | 15,000 | 0.02 |

| Setting | Static | Dynamic |
| --- | ---: | ---: |
| Move success probability | 1 | 0.8 |
| Expected dirt events per step across the map | 0 | 0.18 |
| Base energy divisor | 1 | 1.116 |
| Consumption noise | 0 | 0.05 |
| Maximum increase in consumption at low battery | 0 | 25% |
| Charge taper floor (fraction of the base gain) | 100% | 30% |
| Depletion cost | 300 | 1,000 |

For custom scenarios, common entries in `config` include:

| Option | Meaning |
| --- | --- |
| `obstacles` | `"paper"`, a list of cells, or a random obstacle count. |
| `docks` | A list of dock cells or a random dock count. |
| `start_position` | `"dock"` (the first dock, default), `"random"` (any free cell), or a `(row, column)`. |
| `dock_levels` | Resolution of the relative dock offsets: 1 to `grid_size - 1`, or `"exact"`. Defaults to 3 (less on grids smaller than 4). |
| `obstacle_placement` | `"spread"` or `"uniform"` for random obstacle placement. |
| `resample_obstacles`, `resample_docks` | Regenerate the corresponding random layout at reset. |
| `movement_success_probability` | Probability that an attempted move to a free cell succeeds. |
| `spawn_events_per_step` | Expected number of dirt events per step across cleanable cells. The rate and hotspot weights must give each cell an event probability of at most 1. |
| `initial_battery` | A pair of bounds for the initial battery level. |
| `resample_dirt` | Draw a new initial dirt map in every episode. |
| `dmax`, `initial_dirt_probs`, `clean_power` | Highest dirt level, one probability per level from 0 to `dmax`, and levels removed by one Clean. |
| `dirt_hotspots` | `(row1, col1, row2, col2, factor)` areas where new dirt is `factor` times as likely; the total rate is unchanged. |
| `end_when_clean` | Terminate the episode once no dirt is left. Otherwise it is only truncated at `max_steps`. |
| `max_steps` | Episode horizon, enforced by the environment. |
| `map_seed`, `layout_seed` | Seeds for the initial dirt map and custom random layout. |

The benchmark is headless. Call `reset(seed=...)` to repeat the environment
random stream and pass the same sequence of actions to repeat a rollout.
