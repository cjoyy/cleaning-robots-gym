"""Run a seeded rollout on a custom map using the installed package."""

import gymnasium as gym

from cleaning_robots_gym import ENV_ID


def main() -> None:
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

    with gym.make(ENV_ID, config=config, max_episode_steps=config["max_steps"]) as env:
        obs, _ = env.reset(seed=42)
        env.action_space.seed(42)
        total_reward = 0.0
        for step in range(1, config["max_steps"] + 1):
            obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
            total_reward += reward
            if terminated or truncated:
                break

        print(f"Steps: {step}; observation: {obs.shape}; return: {total_reward:.2f}")
        print(f"Remaining dirt: {info['total_dirt']}; obstacles: {info['obstacles']}")


if __name__ == "__main__":
    main()
