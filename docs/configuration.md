# Environment configuration

Pass a configuration dictionary to `CleaningRobotEnv(config=config)` or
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
