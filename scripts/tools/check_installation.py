"""Check the installed environment; run with python -I to avoid checkout imports."""

import argparse
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
import tempfile

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np

import cleaning_robots_gym


def check_custom_layouts() -> None:
    config = {
        "grid_rows": 2,
        "grid_cols": 2,
        "dock_position": (1, 1),
        "obstacle": {"positions": [(2, 2)]},
        "dock": {"mode": "random", "positions": [(2, 2), (1, 2)]},
        "initial_dirt_levels": [],
        "dirt_dynamics": {"rho0": 1.0, "rho1": 1.0, "rho2": 1.0},
        "initial_battery": 100,
        "max_steps": 3,
    }
    with gym.make(cleaning_robots_gym.ENV_ID, config=config, max_episode_steps=3) as env:
        config["obstacle"]["positions"].clear()
        obs, _ = env.reset(seed=42)
        assert env.observation_space.contains(obs)
        assert env.unwrapped.dock_pos == (1, 2)
        for step in range(1, 4):
            obs, _, terminated, truncated, info = env.step(4)
            assert env.observation_space.contains(obs)
            assert info["obstacles"] == [(2, 2)]
            assert info["total_dirt"] == 2 * step
            assert not terminated and truncated == (step == 3)

    random_config = {
        "grid_rows": 4,
        "grid_cols": 5,
        "dock": {"mode": "random"},
        "obstacle": {"mode": "random", "count": 7},
        "dirt_dynamic": False,
        "initial_dirt_levels": [],
    }
    with cleaning_robots_gym.CleaningRobotEnv(config=random_config) as env:
        obs, _ = env.reset(seed=21)
        dock, obstacles = env.dock_pos, env.obstacles
        assert dock not in obstacles and len(obstacles) == 7
        repeated, _ = env.reset(seed=21)
        np.testing.assert_array_equal(obs, repeated)
        assert (env.dock_pos, env.obstacles) == (dock, obstacles)
        assert env.step(4)[4]["total_dirt"] == 0


def check_benchmark_installation() -> None:
    config = {
        "docks": [(1, 2)],
        "obstacles": [(2, 2)],
        "initial_battery": (0., 0.),
        "max_steps": 2,
    }
    with gym.make(
        cleaning_robots_gym.BENCHMARK_ENV_ID,
        scenario="dynamic",
        grid_size=7,
        config=config,
        render_mode=None,
    ) as env:
        config["docks"].clear()
        obs, info = env.reset(seed=2026)
        assert env.observation_space.contains(obs)
        assert env.unwrapped.dock == (1, 2)
        assert info["initial_battery"] == 0.
        for step in (1, 2):
            obs, _, terminated, truncated, info = env.step(6)
            assert env.observation_space.contains(obs)
            assert info["action"] == "Stay"
            assert not terminated and truncated == (step == 2)
            if step == 1:
                assert info["battery_depleted"] and info["reward_parts"]["relocation"] == -1000.
                assert env.unwrapped.battery == 5.

    for config in (
        {"spawn_events_per_step": 100.0},
        {"spawn_events_per_step": 3.0, "dirt_hotspots": [(1, 2, 1, 2, 10_000)]},
    ):
        try:
            with gym.make(cleaning_robots_gym.BENCHMARK_ENV_ID, config=config):
                pass
        except ValueError as error:
            assert "per-cell probabilities" in str(error)
        else:
            raise AssertionError("Expected an invalid dirt-event probability to be rejected")


def check_installation(video: bool = False) -> None:
    env = cleaning_robots_gym.CleaningRobotEnv()
    try:
        check_env(env, skip_render_check=True)
    finally:
        env.close()

    # Identical seeds and actions must reproduce stochastic transitions.
    first = gym.make(cleaning_robots_gym.ENV_ID)
    second = gym.make(cleaning_robots_gym.ENV_ID)
    try:
        assert first.spec.max_episode_steps == 500
        obs1, _ = first.reset(seed=12345)
        obs2, _ = second.reset(seed=12345)
        np.testing.assert_array_equal(obs1, obs2)
        for action in [0, 1, 2, 3, 4, 5, 6] * 3:
            obs1, reward1, terminated1, truncated1, _ = first.step(action)
            obs2, reward2, terminated2, truncated2, _ = second.step(action)
            np.testing.assert_array_equal(obs1, obs2)
            assert (reward1, terminated1, truncated1) == (reward2, terminated2, truncated2)
            assert first.observation_space.contains(obs1)
            if terminated1 or truncated1:
                break
    finally:
        first.close()
        second.close()

    # Battery depletion relocates within the continuing task; it does not reset it.
    env = gym.make(cleaning_robots_gym.ENV_ID)
    try:
        env.reset(seed=12345)
        base = env.unwrapped
        initial = base._current_state
        away = next(cell for cell in base.traversable_cells if cell != base.dock_pos)
        base._current_state = base._make_state(away, 1, initial.dirt, initial.obstacles)
        _, _, terminated, truncated, info = env.step(4)
        assert info["battery_depleted"] and info["manual_reset"]
        assert info["at_dock"] and info["battery"] == 0
        assert not terminated and not truncated and base._step_count == 1

        env.reset(seed=12345)
        for step in range(500):
            _, _, terminated, truncated, _ = env.step(6)
            assert not terminated
            assert truncated == (step == 499)
    finally:
        env.close()

    check_custom_layouts()
    check_benchmark_installation()

    if video:
        from gymnasium.wrappers import RecordVideo

        with tempfile.TemporaryDirectory() as folder:
            env = gym.make(cleaning_robots_gym.ENV_ID, render_mode="rgb_array")
            recorder = RecordVideo(env, video_folder=folder, episode_trigger=lambda _: True)
            try:
                recorder.reset(seed=12345)
                frame = recorder.render()
                assert frame.ndim == 3 and frame.shape[2] == 3
                assert frame.dtype == np.uint8 and np.ptp(frame) > 0
                for _ in range(8):
                    _, _, terminated, truncated, _ = recorder.step(4)
                    if terminated or truncated:
                        break
            finally:
                recorder.close()
            videos = list(Path(folder).glob("*.mp4"))
            assert videos and all(path.stat().st_size > 0 for path in videos)

    print(f"Installed cleaning-robots-gym {version('cleaning-robots-gym')} checks passed")
    print(f"Imported from {cleaning_robots_gym.__file__}")
    subprocess.run(
        [sys.executable, "-I", "-m", "cleaning_robots_gym", "--render-mode", "none", "--steps", "1"],
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", action="store_true")
    check_installation(parser.parse_args().video)
