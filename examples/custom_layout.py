"""Run a seeded rollout on a custom map using the installed package."""

import argparse
import json
from pathlib import Path

import gymnasium as gym

from cleaning_robots_gym import ENV_ID


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="JSON file exported by the desktop viewer")
    parser.add_argument("--seed", type=int, help="Override the seed saved by the viewer")
    args = parser.parse_args(argv)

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
    seed = 42
    if args.config is not None:
        try:
            saved = json.loads(args.config.read_text(encoding="utf-8"))
            if not isinstance(saved, dict) or saved.get("environment") != ENV_ID or not isinstance(saved.get("config"), dict):
                raise ValueError(f"Expected a configuration exported from {ENV_ID}.")
            config = saved["config"]
            seed = saved["seed"]
        except (OSError, ValueError, KeyError) as exc:
            parser.error(str(exc))
    if args.seed is not None:
        seed = args.seed
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        parser.error("Seed must be a nonnegative integer.")

    options = {"max_episode_steps": config["max_steps"]} if "max_steps" in config else {}
    with gym.make(ENV_ID, config=config, **options) as env:
        obs, _ = env.reset(seed=seed)
        env.action_space.seed(seed)
        total_reward = 0.0
        for step in range(1, env.spec.max_episode_steps + 1):
            _, reward, terminated, truncated, info = env.step(env.action_space.sample())
            total_reward += reward
            if terminated or truncated:
                break

        print(f"Seed: {seed}; steps: {step}; observation: {obs.shape}; return: {total_reward:.2f}")
        print(f"Remaining dirt: {info['total_dirt']}; obstacles: {info['obstacles']}")


if __name__ == "__main__":
    main()
