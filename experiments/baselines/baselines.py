"""Non-RL baselines (uniform random, sweep-and-recharge heuristic) for the static and dynamic tasks.

The environment and task configuration come from a training run's source_snapshot.py and manifest.json,
so they are identical to what the RL agents were trained and evaluated on. Episode k resets with seed
map_seed+k (same initial battery draws as the RL evaluation). Run from the repo root:

    .venv\\Scripts\\python.exe experiments/baselines/baselines.py --out experiments/baselines/baselines.csv
"""
import argparse
import csv
import importlib.util
import json
import os
import sys
from collections import deque, namedtuple

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
RUNS = {'static': os.path.join(REPO, 'experiments', 'logs', 'benchmark_results_v3', 'runs'),
        'dynamic': os.path.join(REPO, 'tmp', 'pilot_dyn', 'runs')}
CLEAN, CHARGE, STAY = 4, 5, 6
Seen = namedtuple('Seen', 'pos battery dirt_here')
_MODULES = {}


def load_env(setting, grid):
    run = os.path.join(RUNS[setting], 'PPO', f'{grid}x{grid}', 'seed_0')
    path = os.path.join(run, 'source_snapshot.py')
    if path not in _MODULES:
        name = f'task_env_{len(_MODULES)}'
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        _MODULES[path] = module
    module = _MODULES[path]
    with open(os.path.join(run, 'manifest.json'), encoding='utf-8') as handle:
        task = json.load(handle)['config']
    return module.StandaloneCleaningRobotEnv(module.TaskConfig(**task)), task


def decode(obs, grid, capacity=100., dmax=3.):
    """Read position, battery and the dirt under the robot back out of the agent's observation."""
    row = int(round((float(obs[0]) + 1) * (grid - 1) / 2)) + 1
    col = int(round((float(obs[1]) + 1) * (grid - 1) / 2)) + 1
    battery = (float(obs[2]) + 1) * capacity / 2
    status = (float(obs[3]) + 1) * (2 + dmax) / 2  # 1 = dock, otherwise 2 + dirt
    return Seen((row, col), battery, max(0., status - 2))


class RandomPolicy:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def act(self, obs):
        return int(self.rng.integers(7))


class SweepPolicy:
    """Serpentine coverage with return-to-dock charging.

    Uses only the RL observation (position, battery, dirt under the robot), the obstacle map and its own
    memory. It never reads the global dirt state. patrol=True keeps sweeping back and forth (dirt arrives);
    patrol=False waits at the dock after one full sweep (nothing gets dirty again).
    """
    DELTAS = ((-1, 0), (1, 0), (0, 1), (0, -1))  # N, S, E, W, same order as the environment
    MARGIN = 1.5  # safety factor on the energy expected for the way home

    def __init__(self, grid, obstacles, dock, task, patrol):
        self.grid, self.obstacles, self.dock, self.patrol = grid, set(obstacles), dock, patrol
        self.capacity, self.dmax = task['capacity'], task['dmax']
        self.charge_gain = task['charge_gain'][0]
        worst = (1 + task.get('discharge_rise', 0.)) * (1 + task.get('consumption_noise', 0.))
        self.move_need = task['move_energy'][0] * worst / task['movement_success_probability']
        self.clean_need = task['clean_energy'][0] * worst
        self.route = [(r, c) for r in range(1, grid + 1)
                      for c in (range(1, grid + 1) if r % 2 else range(grid, 0, -1))
                      if (r, c) not in self.obstacles and (r, c) != dock]
        self.index, self.direction, self.finished = 0, 1, False
        self.mode = 'charge'  # top up before the first departure
        self.home = self._distances(dock)
        self._goal = None

    @classmethod
    def for_env(cls, env, task, setting):
        return cls(task['grid_size'], env.obstacles, env.dock, task, patrol=setting == 'dynamic')

    def _neighbours(self, cell):
        for action, (dr, dc) in enumerate(self.DELTAS):
            nxt = (cell[0] + dr, cell[1] + dc)
            if 1 <= nxt[0] <= self.grid and 1 <= nxt[1] <= self.grid and nxt not in self.obstacles:
                yield action, nxt

    def _distances(self, goal):
        dist = {goal: 0}
        queue = deque([goal])
        while queue:
            cell = queue.popleft()
            for _, nxt in self._neighbours(cell):
                if nxt not in dist:
                    dist[nxt] = dist[cell] + 1
                    queue.append(nxt)
        return dist

    def _step_towards(self, pos, dist):
        return min(self._neighbours(pos), key=lambda pair: dist[pair[1]])[0]

    def _advance(self):
        nxt = self.index + self.direction
        if not 0 <= nxt < len(self.route):
            if not self.patrol:
                self.finished = True
                return
            self.direction = -self.direction
            nxt = self.index + self.direction
        self.index = nxt

    def act(self, obs):
        seen = decode(obs, self.grid, self.capacity, self.dmax)
        pos, battery = seen.pos, seen.battery
        if self.mode != 'work':
            if pos == self.dock:
                if battery < self.capacity - 1e-3:
                    self.mode = 'charge'
                    return CHARGE
                self.mode = 'work'
        if self.mode == 'work' and pos != self.dock:
            if battery <= self.MARGIN * self.home[pos] * self.move_need + 2 * self.clean_need:
                self.mode = 'return'
        if self.mode == 'return':
            return self._step_towards(pos, self.home)
        if seen.dirt_here > 1e-4:
            return CLEAN
        while not self.finished and pos == self.route[self.index]:
            self._advance()
        if self.finished:
            if pos != self.dock:
                return self._step_towards(pos, self.home)
            return CHARGE if battery < self.capacity - self.charge_gain else STAY
        target = self.route[self.index]
        for action, nxt in self._neighbours(pos):
            if nxt == target:
                return action
        if self._goal != target:
            self._goal, self._goal_dist = target, self._distances(target)
        return self._step_towards(pos, self._goal_dist)


def run_episode(env, policy, seed):
    obs, _ = env.reset(seed=seed)
    capacity = env.config.dmax * len(env.cleanable_cells)
    total = dirt_sum = 0.
    steps = depletions = 0
    clean_at = ''
    done = False
    while not done:
        obs, reward, terminated, truncated, info = env.step(policy.act(obs))
        done = terminated or truncated
        steps += 1
        total += float(reward)
        dirt_sum += info['total_dirt']
        depletions += int(info['battery_depleted'])
        if clean_at == '' and info['total_dirt'] == 0:
            clean_at = steps
    return dict(steps=steps, remaining_pct=100 * float(sum(env.dirt.values())) / capacity,
                mean_remaining_pct=100 * dirt_sum / steps / capacity, depletions=depletions,
                steps_to_clean=clean_at, **{'return': total})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--setting', nargs='+', default=['static', 'dynamic'], choices=['static', 'dynamic'])
    parser.add_argument('--grid', nargs='+', type=int, default=[14, 20, 25, 40, 50])
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--base-seed', type=int, default=7000)
    parser.add_argument('--out', default='baselines.csv')
    args = parser.parse_args()
    fields = ['policy', 'setting', 'grid', 'episode', 'steps', 'remaining_pct', 'mean_remaining_pct',
              'depletions', 'steps_to_clean', 'return']
    rows = []
    for setting in args.setting:
        for grid in args.grid:
            for name in ('random', 'sweep'):
                for k in range(args.episodes):
                    env, task = load_env(setting, grid)
                    policy = (RandomPolicy(args.base_seed + k) if name == 'random'
                              else SweepPolicy.for_env(env, task, setting))
                    result = run_episode(env, policy, task['map_seed'] + k)
                    rows.append(dict(policy=name, setting=setting, grid=grid, episode=k, **result))
                group = rows[-args.episodes:]
                print(f"{setting:7s} {grid}x{grid} {name:6s} "
                      f"remaining {np.mean([r['remaining_pct'] for r in group]):6.2f}%  "
                      f"depletions {np.mean([r['depletions'] for r in group]):8.2f}  "
                      f"return {np.mean([r['return'] for r in group]):10.0f}", flush=True)
    with open(args.out, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
