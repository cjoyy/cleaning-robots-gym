"""Behaviour tests for the non-RL baselines. Run: python -m unittest test_baselines (from this folder)."""
import unittest

import numpy as np

from baselines import RandomPolicy, SweepPolicy, decode, load_env, run_episode

CLEAN, CHARGE = 4, 5


class DecodeTest(unittest.TestCase):
    def test_decode_recovers_position_battery_and_dirt_under_robot(self):
        env, task = load_env('dynamic', 14)
        obs, _ = env.reset(seed=2026)
        rng = np.random.default_rng(0)
        checked = 0
        for _ in range(600):
            seen = decode(obs, task['grid_size'])
            self.assertEqual(seen.pos, env.pos)
            self.assertAlmostEqual(seen.battery, env.battery, places=3)
            if env.pos != env.dock:
                self.assertAlmostEqual(seen.dirt_here, env.dirt[env.pos], places=4)
                checked += 1
            obs, *_ = env.step(int(rng.integers(7)))
        self.assertGreater(checked, 100)


class RandomPolicyTest(unittest.TestCase):
    def test_uses_all_actions_and_repeats_with_the_same_seed(self):
        a, b = RandomPolicy(3), RandomPolicy(3)
        seq_a = [a.act(None) for _ in range(500)]
        self.assertEqual(seq_a, [b.act(None) for _ in range(500)])
        self.assertEqual(set(seq_a), set(range(7)))


class SweepPolicyTest(unittest.TestCase):
    def test_cleans_the_whole_static_map(self):
        for seed in (2026, 2027, 2028):
            env, task = load_env('static', 14)
            run_episode(env, SweepPolicy.for_env(env, task, 'static'), seed)
            self.assertEqual(float(sum(env.dirt.values())), 0.0, f'seed {seed}')

    def test_never_runs_out_of_battery(self):
        for setting, grid in (('static', 14), ('static', 50), ('dynamic', 14), ('dynamic', 50)):
            env, task = load_env(setting, grid)
            result = run_episode(env, SweepPolicy.for_env(env, task, setting), 2026)
            self.assertEqual(result['depletions'], 0, f'{setting} {grid}')

    def test_charges_to_full_before_leaving_an_empty_start(self):
        env, task = load_env('static', 14)
        env.reset(seed=2026)
        env.battery = 0.0
        obs = env._obs()
        policy = SweepPolicy.for_env(env, task, 'static')
        for _ in range(100):
            action = policy.act(obs)
            if action != CHARGE:
                break
            obs, *_ = env.step(action)
        self.assertAlmostEqual(env.battery, task['capacity'], places=6)
        self.assertEqual(env.pos, env.dock)
        self.assertEqual(env.depletions, 0)

    def test_keeps_patrolling_when_dirt_arrives(self):
        env, task = load_env('dynamic', 14)
        obs, _ = env.reset(seed=2026)
        policy = SweepPolicy.for_env(env, task, 'dynamic')
        visits = {cell: 0 for cell in env.cleanable_cells}
        previous = None
        for _ in range(env.max_steps):
            obs, *_ = env.step(policy.act(obs))
            if env.pos != previous and env.pos in visits:
                visits[env.pos] += 1
            previous = env.pos
        self.assertGreaterEqual(min(visits.values()), 2)

    def test_waits_at_dock_once_a_static_map_is_clean(self):
        env, task = load_env('static', 14)
        obs, _ = env.reset(seed=2026)
        policy = SweepPolicy.for_env(env, task, 'static')
        tail = []
        for step in range(env.max_steps):
            action = policy.act(obs)
            obs, *_ = env.step(action)
            if step >= env.max_steps - 200:
                tail.append((env.pos, action))
        self.assertTrue(all(pos == env.dock and action != CLEAN for pos, action in tail))


class RunEpisodeTest(unittest.TestCase):
    def test_reports_dirt_as_share_of_whole_grid_capacity(self):
        env, task = load_env('static', 14)
        result = run_episode(env, RandomPolicy(0), 2026)
        capacity = task['dmax'] * len(env.cleanable_cells)
        self.assertAlmostEqual(result['remaining_pct'], 100 * float(sum(env.dirt.values())) / capacity)
        self.assertEqual(result['steps'], env.max_steps)
        self.assertGreater(result['mean_remaining_pct'], 0)


if __name__ == '__main__':
    unittest.main()
