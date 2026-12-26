# Cleaning Robots Gym

![Cleaning Robots Gym viewer showing a grid, robot, charging dock, local observation, and episode metrics](docs/media/cleaning-robots-v0.png)

A [Gymnasium](https://gymnasium.farama.org/) environment for a cleaning robot that navigates a grid, removes dirt, and returns to its dock to charge. The dashed square shows the robot's local observation window. The panel tracks battery level, remaining dirt, and episode return.

[Try the desktop viewer](#try-the-desktop-viewer) · [Use it from Python](#use-it-from-python) · [Benchmark appendix](docs/benchmark-appendix.md)

## Try the desktop viewer

From this checkout, use Python 3.10 or newer with Tkinter installed.

\`\`\`bash
python -m pip install ".[render]"
cleaning-robots-viewer
\`\`\`

1. **Play** to see a random controller in action. Select a move, **Clean**, **Charge**, or **Stay** and click **Step** to drive the robot yourself.
2. Select **Custom layout**, set **Rows**, **Columns**, and **Seed**, then click **Edit layout**. Choose the dock and click cells to add or remove obstacles. Click **Apply & reset**. Use **Random layout** to generate a connected grid.
3. Open **Dynamics**. Try a move success probability of \`1.0\` for deterministic moves. With **Allow new dirt** on, try raising the clean-cell chance from \`0.003\` to \`0.03\`. Each chance is per cell and per step. Click **Apply & reset**.
4. Use **Save config** to save the layout, dynamics, and seed in one JSON file. Use **Load config** to reopen it. To run the saved setup from Python, pass its path to the example below.

\`\`\`bash
python examples/custom_layout.py --config scenario.json
\`\`\`

For a quick comparison, hold the seed and action sequence fixed and change one setting at a time. The desktop viewer runs \`CleaningRobots-v0\`. The web viewer shows recorded benchmark episodes.

## Use it from Python

For headless use, install with \`python -m pip install .\`. Importing the package registers both environment IDs. Use \`CleaningRobots-v0\` for the desktop viewer and compatible custom scenarios. Use \`CleaningRobots-v1\` for the static and dynamic benchmark presets and their action encoding.

\`\`\`python
import gymnasium as gym
import cleaning_robots_gym

config = {
    "docks": [(1, 2)],
    "obstacles": [(2, 3), (3, 4)],
    "spawn_events_per_step": 0.3,
}

with gym.make("CleaningRobots-v1", scenario="dynamic", grid_size=14, config=config) as env:
    observation, info = env.reset(seed=2026)
    env.action_space.seed(2026)
    observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
\`\`\`

Coordinates are **1-based (row, column)** from the top-left. Both environments return a 14-feature observation. Keep the environment ID with saved policies because the indices of **Clean**, **Charge**, and **Stay** differ between versions. See the [configuration guide](docs/configuration.md) for action order, available settings, and training with PPO.

[MIT License](LICENSE)
