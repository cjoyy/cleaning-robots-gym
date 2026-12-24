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
sys.path.insert(0, REPO)
from cleaning_robots_gym.envs.benchmark_env import CleaningRobotsBenchmarkEnv  # noqa: E402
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

    def test_tiny_grids_work_with_default_dock_levels(self):
        for grid in (2, 3):
            e = env(grid, obstacles=0)
            self.assertEqual(e.dock_levels, grid - 1)
            e.reset(seed=0)

    def test_dense_uniform_obstacles(self):
        for seed in range(10):
            e = env(8, obstacles=45, obstacle_placement='uniform', layout_seed=seed)
            self.assertEqual((len(e.obstacles), len(e.cleanable_cells)), (45, 18))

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


class StartDirtEndHotspotsLevels(unittest.TestCase):

    def test_start_cell_listed(self):
        e = env(8, start_position=(5, 5))
        e.reset(seed=0)
        self.assertEqual(e.pos, (5, 5))

    def test_random_start_is_a_free_cell_fixed_by_the_seed(self):
        e = env(8, obstacles=20, obstacle_placement='uniform', start_position='random')
        starts = []
        for seed in [*range(30), 0]:
            e.reset(seed=seed)
            self.assertNotIn(e.pos, e.obstacles)
            starts.append(e.pos)
        self.assertGreater(len(set(starts)), 5)
        self.assertEqual(starts[0], starts[-1])

    def test_listed_start_is_kept_free_of_random_obstacles(self):
        e = env(8, obstacles=40, obstacle_placement='uniform', resample_obstacles=True, start_position=(6, 6))
        for seed in range(20):
            e.reset(seed=seed)
            self.assertNotIn((6, 6), e.obstacles)

    def test_invalid_start_is_rejected(self):
        for bad in ((2, 4), (0, 1), (9, 9), 'corner'):
            with self.assertRaises(ValueError, msg=bad):
                env(7, start_position=bad)

    def test_initial_dirt_fixed_by_default_or_new_every_episode(self):
        def dirt(e, seed):
            e.reset(seed=seed)
            return e.dirt.data.copy()

        fixed = env(10)
        np.testing.assert_array_equal(dirt(fixed, 1), dirt(fixed, 2))
        fresh = env(10, resample_dirt=True)
        self.assertFalse(np.array_equal(dirt(fresh, 1), dirt(fresh, 2)))
        np.testing.assert_array_equal(dirt(fresh, 1), dirt(fresh, 1))

    def test_episode_can_end_when_everything_is_clean(self):
        for flag in (False, True):
            e = env(8, obstacles=0, initial_dirt_probs=(1, 0, 0, 0), spawn_events_per_step=0, end_when_clean=flag)
            e.reset(seed=0)
            e.pos, e.battery = (4, 4), 100.
            e.dirt[(4, 4)] = 1.
            self.assertEqual(e.step(4)[2], flag)

    def test_otherwise_the_episode_is_only_cut_at_the_horizon(self):
        e = env(8, obstacles=0, end_when_clean=True, max_steps=3)
        e.reset(seed=0)
        e.pos, e.battery = (4, 4), 1e-9
        ends = [e.step(2)[2:5] for _ in range(3)]
        self.assertTrue(ends[0][2]['battery_depleted'])  # an empty battery leads to a rescue, not to the end
        self.assertEqual([(t, c) for t, c, _ in ends], [(False, False), (False, False), (False, True)])

    def test_hotspots_move_new_dirt_without_changing_its_total_rate(self):
        def hits(factor):
            e = env(8, obstacles=0, initial_dirt_probs=(1, 0, 0, 0), spawn_events_per_step=2,
                    dirt_hotspots=[(1, 1, 4, 8, factor)])
            top = bottom = 0
            for seed in range(300):
                e.reset(seed=seed)
                e.step(6)
                for (row, _), value in e.dirt.items():
                    if value:
                        top, bottom = top + (row <= 4), bottom + (row > 4)
            return top, bottom

        top, bottom = hits(0)
        self.assertEqual(top, 0)
        self.assertTrue(450 < bottom < 750, bottom)  # 2 events per step over 300 steps
        top, bottom = hits(9)
        self.assertGreater(top, 5 * bottom)
        self.assertTrue(450 < top + bottom < 750, top + bottom)

    def test_invalid_hotspots_are_rejected(self):
        for bad in ([(1, 1, 9, 9, 2)], [(3, 3, 2, 2, 2)], [(1, 1, 2, 2, -1)], [(1, 1, 8, 8, 0)], [(1, 1, 2, 2)]):
            with self.assertRaises(ValueError, msg=bad):
                env(8, dirt_hotspots=bad)

    def test_number_of_dirt_levels_and_cleaning_strength(self):
        e = env(10, dmax=5, initial_dirt_probs=(.1, .1, .2, .2, .2, .2), clean_power=2)
        obs = e.reset(seed=0)[0]
        self.assertEqual(e.dirt.data.max(), 5)
        self.assertTrue(e.observation_space.contains(obs))
        e.pos, e.battery = (5, 5), 100.
        e.dirt[(5, 5)] = 5.
        info = e.step(4)[4]
        self.assertEqual((e.dirt[(5, 5)], info['dirt_removed']), (3., 2.))
        self.assertAlmostEqual(info['reward_parts']['clean'], -.1 + 15 * 2 / 5)

    def test_invalid_dirt_levels_are_rejected(self):
        for bad in (dict(dmax=5), dict(dmax=0), dict(dmax=2.5), dict(clean_power=0)):
            with self.assertRaises(ValueError, msg=bad):
                env(8, **bad)


class PackagedEnvironmentMatchesTheNotebook(unittest.TestCase):
    """gym.make('CleaningRobots-v1') must be the environment of the single notebook."""

    def test_gym_ids(self):
        with gym.make('CleaningRobots-v1', scenario='static', grid_size=7) as new:
            self.assertIsInstance(new.unwrapped, CleaningRobotsBenchmarkEnv)
        with gym.make('CleaningRobots-v0') as old:
            self.assertNotIsInstance(old.unwrapped, CleaningRobotsBenchmarkEnv)
        self.assertNotIn('CleaningRobotsBenchmark-v0', gym.registry)

    def test_same_steps_with_every_setting(self):
        every = dict(obstacles=10, obstacle_placement='uniform', resample_obstacles=True, docks=2,
                     resample_docks=True, dock_levels='exact', start_position='random', resample_dirt=True, dmax=5,
                     initial_dirt_probs=(.3, .2, .2, .1, .1, .1), clean_power=2., dirt_hotspots=[(1, 1, 4, 8, 3)],
                     end_when_clean=True, max_steps=200)
        cases = (('dynamic', 8, every), ('static', 14, {}), ('dynamic', 3, dict(obstacles=0)),
                 ('static', 8, dict(obstacles=45, obstacle_placement='uniform', start_position=(1, 1))))
        for scenario, grid, config in cases:
            packaged = CleaningRobotsBenchmarkEnv(scenario=scenario, grid_size=grid, config=config)
            notebook = env(grid, **(dict(STATIC, **config) if scenario == 'static' else config))
            rng = np.random.default_rng(2)
            for seed in (3, None, None):
                np.testing.assert_array_equal(packaged.reset(seed=seed)[0], notebook.reset(seed=seed)[0])
                for _ in range(200):
                    action = int(rng.integers(7))
                    a, b = packaged.step(action), notebook.step(action)
                    np.testing.assert_array_equal(a[0], b[0])
                    self.assertEqual(a[1:], b[1:])
                    if b[2] or b[3]:
                        break


if __name__ == '__main__':
    unittest.main()
