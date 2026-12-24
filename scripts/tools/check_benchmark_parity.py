"""Check the installed benchmark against the committed experiment notebook."""

import ast
from dataclasses import dataclass
from pathlib import Path
import json
import unittest

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from cleaning_robots_gym import BENCHMARK_ENV_ID


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "experiments/kaggle/joy_benchmark/ppo.ipynb"


def load_reference():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cell = next(cell for cell in notebook["cells"] if cell["id"] == "embedded-inputs")
    data = {
        statement.targets[0].id: ast.literal_eval(statement.value)
        for statement in ast.parse("".join(cell["source"])).body
        if isinstance(statement, ast.Assign)
        and statement.targets[0].id in {"PROFILES", "ENVIRONMENT_SOURCES", "OBSTACLES_BY_GRID"}
    }
    environments = {}
    for key in ("static_large", "dynamic_large"):
        symbols = {
            "dataclass": dataclass, "gym": gym, "spaces": spaces, "np": np,
            "OBSTACLES_BY_GRID": data["OBSTACLES_BY_GRID"],
        }
        exec(compile(data["ENVIRONMENT_SOURCES"][key], str(NOTEBOOK), "exec"), symbols)
        environments[key] = symbols
    return data["PROFILES"], environments


class BenchmarkParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profiles, cls.references = load_reference()

    def compare_rollout(self, scenario, grid):
        profile = self.profiles[f"{grid}:{scenario}"]
        source = self.references[profile["environment"]]
        # Match the uniform initial battery setting used for the paper evaluation.
        task = source["TaskConfig"](**{**profile["task"], "initial_battery": [0., 100.]})
        actions = np.random.default_rng(135).integers(0, 7, task.max_steps)
        observed = {"slipped": False, "spawned": False, "depleted": False}
        with gym.make(BENCHMARK_ENV_ID, scenario=scenario, grid_size=grid) as actual:
            with source["StandaloneCleaningRobotEnv"](task) as expected:
                env = actual.unwrapped
                self.assertEqual(tuple(env.ACTIONS), tuple(expected.ACTIONS))
                self.assertEqual(env.obstacles, expected.obstacles)
                self.assertEqual(env.dock, expected.dock)
                self.assertEqual(env.max_steps, task.max_steps)
                self.assertEqual(env.config.relocation_cost, task.relocation_cost)
                self.assertEqual(env.config.remaining_exponent, task.remaining_exponent)

                for seed, schedule in ((2026, actions), (None, actions[:10])):
                    obs, _ = actual.reset(seed=seed)
                    ref, _ = expected.reset(seed=seed)
                    np.testing.assert_array_equal(obs, ref)
                    self.assertEqual(env.initial_dirt, expected.initial_dirt)
                    self.assertEqual(env.battery, expected.battery)
                    for step, action in enumerate(schedule, start=1):
                        obs, reward, term, trunc, info = actual.step(action)
                        ref, ref_reward, ref_term, ref_trunc, ref_info = expected.step(action)
                        np.testing.assert_array_equal(obs, ref)
                        self.assertEqual((reward, term, trunc), (ref_reward, ref_term, ref_trunc))
                        self.assertEqual(trunc, step == task.max_steps)
                        self.assertEqual((env.pos, env.battery), (expected.pos, expected.battery))
                        self.assertEqual(
                            {name: info[name] for name in ref_info},
                            ref_info,
                        )
                        observed["slipped"] |= info["slipped"]
                        observed["spawned"] |= info["exogenous_added"] > 0
                        observed["depleted"] |= info["battery_depleted"]
                    np.testing.assert_array_equal(env.dirt.data, expected.dirt.data)

        if scenario == "static":
            self.assertFalse(observed["slipped"] or observed["spawned"])
        else:
            self.assertTrue(observed["slipped"] and observed["spawned"])
        return observed

    def test_static(self):
        self.run_suite("static")

    def test_dynamic(self):
        self.run_suite("dynamic")

    def run_suite(self, scenario):
        depleted = False
        for grid in (7, 14, 20, 25, 40, 50):
            with self.subTest(grid=grid):
                depleted |= self.compare_rollout(scenario, grid)["depleted"]
        self.assertTrue(depleted, "At least one rollout must cover depletion and recovery")


if __name__ == "__main__":
    unittest.main()
