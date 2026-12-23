from cleaning_robots_gym.envs.cleaning_robot_env import CleaningRobotEnv
from cleaning_robots_gym.envs.cleaning_robot_env import VacuumCleaningEnv
from cleaning_robots_gym.envs.cleaning_robot_env import register_env_variant
from cleaning_robots_gym.utils.config import load_env_config

ENV_ID = "CleaningRobots-v0"


def register_envs() -> None:
    """Register Cleaning Robots Gym environments with Gymnasium."""
    register_env_variant(ENV_ID, "cleaning_robots_v0")


register_envs()

__all__ = [
    "CleaningRobotEnv",
    "ENV_ID",
    "VacuumCleaningEnv",
    "load_env_config",
    "register_envs",
]
