from gymnasium.envs.registration import register, registry

from cleaning_robots_gym.envs.cleaning_robot_env import CleaningRobotEnv
from cleaning_robots_gym.envs.cleaning_robot_env import VacuumCleaningEnv
from cleaning_robots_gym.envs.cleaning_robot_env import register_env_variant
from cleaning_robots_gym.utils.config import load_env_config

ENV_ID = "CleaningRobots-v0"
BENCHMARK_ENV_ID = "CleaningRobotsBenchmark-v0"


def register_envs() -> None:
    """Register Cleaning Robots Gym environments with Gymnasium."""
    register_env_variant(ENV_ID, "cleaning_robots_v0")
    if BENCHMARK_ENV_ID not in registry:
        register(
            id=BENCHMARK_ENV_ID,
            entry_point="cleaning_robots_gym.envs.benchmark_env:CleaningRobotsBenchmarkEnv",
        )


register_envs()

__all__ = [
    "BENCHMARK_ENV_ID",
    "CleaningRobotEnv",
    "ENV_ID",
    "VacuumCleaningEnv",
    "load_env_config",
    "register_envs",
]
