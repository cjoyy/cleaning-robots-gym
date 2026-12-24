"""Tests for the configurable environment. Run from this folder:

    ..\\..\\.venv\\Scripts\\python.exe -m unittest test_configurable_env
"""
from dataclasses import dataclass
import json
import os
import sys
from types import ModuleType
import unittest

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_notebooks  # noqa: E402  (the environments the five existing notebooks embed)
import configurable_env as ce  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
GRIDS = (7, 14, 20, 25, 40, 50)
# The deterministic (static) task as a special case of the configurable one.
STATIC = dict(spawn_events_per_step=0., movement_success_probability=1., consumption_noise=0., discharge_rise=0.,
              charge_taper_floor=1., energy_divisor=1., relocation_cost=300.)


def old_env(key, sources, obstacles, task):
    name = 'old_' + key
    if name not in sys.modules:
        module = ModuleType(name)
        module.__dict__.update(gym=gym, spaces=spaces, np=np, torch=torch, dataclass=dataclass,
                               OBSTACLES_BY_GRID=obstacles)
        sys.modules[name] = module
        exec(compile(sources[key], name, 'exec'), module.__dict__)
    module = sys.modules[name]
    return module.StandaloneCleaningRobotEnv(module.TaskConfig(**task))


class SameAsTrainedEnvironment(unittest.TestCase):
    """Default values must reproduce, step by step, what the policies were trained on."""

    @classmethod
    def setUpClass(cls):
        cls.profiles, cls.sources, _, cls.obstacles = build_notebooks.inputs()

    def compare(self, grid, stage):
        profile = self.profiles[f'{grid}:{stage}']
        horizon = min(profile['task']['max_steps'], 3000)
        old_task = dict(profile['task'], max_steps=horizon, initial_battery=[0., 100.])
        overrides = STATIC if stage == 'static' else {}
        new_task = ce.make_task(grid, max_steps=horizon, **overrides)
        a = old_env(profile['environment'], self.sources, self.obstacles, old_task)
        b = ce.StandaloneCleaningRobotEnv(ce.TaskConfig(**new_task))
        rng = np.random.default_rng(1)
        depletions = 0
        for episode in range(4):
            seed = 5 if episode == 0 else None  # later episodes continue the same random stream, as in training
            oa, _ = a.reset(seed=seed)
            ob, _ = b.reset(seed=seed)
            np.testing.assert_array_equal(oa, ob)
            done = False
            while not done:
                action = int(rng.choice(7, p=[.18, .18, .18, .18, .16, .08, .04]))
                oa, ra, _, da, ia = a.step(action)
                ob, rb, _, done, ib = b.step(action)
                np.testing.assert_array_equal(oa, ob)
                self.assertEqual((ra, da, ia['total_dirt'], ia['battery_depleted']),
                                 (rb, done, ib['total_dirt'], ib['battery_depleted']))
                depletions += ib['battery_depleted']
        return depletions

    def test_dynamic_task_all_grids(self):
        self.assertGreater(sum(self.compare(g, 'dynamic') for g in GRIDS), 0)

    def test_static_task_is_a_special_case(self):
        self.assertGreater(sum(self.compare(g, 'static') for g in GRIDS), 0)

    def test_default_task_equals_the_manifests_of_the_trained_runs(self):
        for grid in GRIDS:
            root = 'tmp/g7/dynamic/runs' if grid == 7 else 'tmp/pilot_dyn/runs'
            path = os.path.join(REPO, root, 'PPO', f'{grid}x{grid}', 'seed_0', 'manifest.json')
            if not os.path.exists(path):
                self.skipTest('trained runs are not on this machine')
            with open(path, encoding='utf-8') as handle:
                trained = json.load(handle)['config']
            task = ce.make_task(grid)
            for key, value in task.items():
                if key in trained:
                    expected = trained[key]
                    if isinstance(expected, list) and not isinstance(value, (list, tuple)):
                        self.assertEqual(expected[0], expected[1], key)
                        expected = expected[0]
                    self.assertEqual(json.loads(json.dumps(value)), expected, f'{grid}: {key}')


def env(grid, **overrides):
    return ce.StandaloneCleaningRobotEnv(ce.TaskConfig(**ce.make_task(grid, **overrides)))


class Configuration(unittest.TestCase):

    def test_paper_layout_matches_the_existing_obstacles(self):
        obstacles = build_notebooks.inputs()[3]
        for grid in GRIDS:
            self.assertEqual(env(grid).obstacles, set(obstacles[grid]), grid)

    def test_any_grid_size_and_obstacle_count(self):
        for grid, count, placement in ((5, 3, 'uniform'), (11, 40, 'uniform'), (33, 60, 'spread'), (60, 0, 'spread')):
            e = env(grid, obstacles=count, obstacle_placement=placement)
            self.assertEqual(len(e.obstacles), count)
            self.assertNotIn((1, 1), e.obstacles)
            self.assertEqual(len(e.cleanable_cells), grid * grid - count - 1)
            self.assertEqual(e.reset(seed=0)[0].shape, (14,))

    def test_listed_obstacles_and_dock(self):
        e = env(8, obstacles=[(3, 3), (5, 6)], docks=[(8, 8)])
        self.assertEqual(e.obstacles, {(3, 3), (5, 6)})
        e.reset(seed=0)
        self.assertEqual(e.pos, (8, 8))

    def test_invalid_layouts_are_rejected(self):
        for bad in (dict(obstacles=[(1, 1)]),                          # obstacle on the dock
                    dict(obstacles=[(7, 8), (8, 7)]),                  # corner cell (8, 8) is enclosed
                    dict(obstacles=[(9, 9)]), dict(docks=[(0, 1)]),    # outside the grid
                    dict(docks=[(2, 2), (2, 2)]), dict(dock_levels=0), dict(dock_levels=8), dict(obstacles=-1),
                    dict(resample_obstacles=True),                     # nothing random to resample
                    dict(obstacles=[(3, 3)], resample_obstacles=True), dict(resample_docks=True)):
            with self.assertRaises(ValueError, msg=bad):
                env(8, **bad)

    def test_dock_levels_from_sign_only_to_exact_offset(self):
        for levels, expected in ((1, (-1, 1)), (3, (-1 / 3, 1 / 3)), ('exact', (-.3, .1)), (10, (-.3, .1))):
            e = env(11, obstacles=0, dock_levels=levels)
            e.reset(seed=0)
            e.pos = (2, 4)  # dock (1, 1) is 3 cells west and 1 cell north
            np.testing.assert_allclose(e._obs()[-2:], expected, rtol=1e-6)

    def test_several_docks_use_the_nearest_one(self):
        e = env(10, obstacles=[], docks=[(1, 1), (10, 10)], dock_levels='exact')
        self.assertEqual(len(e.cleanable_cells), 98)
        e.reset(seed=0)
        self.assertEqual(e.pos, (1, 1))
        e.pos = (9, 10)
        np.testing.assert_allclose(e._obs()[-2:], (0, -1 / 9), rtol=1e-6)  # the dock at (10, 10) is one cell south
        self.assertAlmostEqual(float(e._obs()[3 + 3]), 2 * 1 / 5 - 1, places=6)  # 3x3 view: southern cell is a dock
        e.pos, e.battery = (10, 10), 10.
        e.step(5)
        self.assertGreater(e.battery, 10.)  # the second dock charges
        e.pos, e.battery = (9, 9), 1e-9
        info = e.step(4)[4]
        self.assertTrue(info['battery_depleted'])
        self.assertEqual(e.pos, (10, 10))  # rescued to the nearest dock

    def test_random_layout_once_or_every_episode(self):
        def layout(e):
            return frozenset(e.obstacles), tuple(e.docks)

        once = env(12, obstacles=20, docks=2)
        first = layout(once)
        once.reset(seed=1)
        once.reset()
        self.assertEqual(layout(once), first)
        self.assertEqual(layout(env(12, obstacles=20, docks=2)), first)

        every = env(12, obstacles=20, docks=2, resample_obstacles=True, resample_docks=True)
        seen = []
        for seed in (1, 2, 1):
            every.reset(seed=seed)
            seen.append(layout(every))
            self.assertEqual(len(every.obstacles), 20)
            self.assertFalse(set(every.docks) & every.obstacles)
            self.assertEqual(every.pos, every.docks[0])
        self.assertNotEqual(seen[0], seen[1])
        self.assertEqual(seen[0], seen[2])  # the episode seed fixes the layout

        docks_only = env(12, obstacles=20, docks=1, resample_docks=True)
        obstacles = set(docks_only.obstacles)
        for seed in range(5):
            docks_only.reset(seed=seed)
            self.assertEqual(docks_only.obstacles, obstacles)
            self.assertFalse(set(docks_only.docks) & obstacles)


if __name__ == '__main__':
    unittest.main()
