"""Cleaning-robot environment in which every experimental variable is a field of TaskConfig.

The deterministic (static) task is the special case spawn_events_per_step=0, movement_success_probability=1,
consumption_noise=0, discharge_rise=0 and charge_taper_floor=1.  A random number is drawn only when the
matching probability or noise is not degenerate.

Cells are (row, column), 1-based; row 1 is the northern edge.  Episodes are truncated at max_steps; they
terminate earlier only with end_when_clean.
"""
from collections import deque
from dataclasses import dataclass
import random

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch


# Values used in the paper per grid size: Move energy of the deterministic task and the horizon.
PAPER_SIZES = {7: (1., 500), 14: (.25, 2000), 20: (.1225, 4000), 25: (.0784, 6500), 40: (.03, 10_000),
               50: (.02, 15_000)}
# obstacles='paper': fixed 7x7 layout, and this many spread obstacles on the other sizes (about 7% of the cells).
PAPER_LAYOUT_7 = ((2, 4), (3, 6), (4, 2), (5, 5), (6, 3))
PAPER_OBSTACLE_COUNTS = {14: 14, 20: 28, 25: 44, 40: 112, 50: 175}


@dataclass
class TaskConfig:
    # Map
    grid_size: int = 14
    obstacles: object = 'paper'        # 'paper', a number of random obstacles, or a list of (row, column)
    obstacle_placement: str = 'spread'  # for a number: 'spread' (never touching) or 'uniform' (anywhere)
    docks: object = ((1, 1),)          # a list of (row, column), or a number of random docks
    resample_obstacles: bool = False   # True: new random obstacles in every episode
    resample_docks: bool = False       # True: new random dock cells in every episode
    layout_seed: int = 2026
    start_position: object = 'dock'    # 'dock' (the first one), 'random' (any free cell) or (row, column)
    dock_levels: object = 3            # relative dock distance: 1 (sign only) ... grid_size-1, or 'exact'
    # Episode
    max_steps: int = 2000
    end_when_clean: bool = False       # True: the episode ends once no dirt is left
    # Dirt
    map_seed: int = 2026               # initial dirt map
    resample_dirt: bool = False        # True: a new initial dirt map in every episode
    dmax: float = 3.                   # highest dirt level (a whole number)
    initial_dirt_probs: tuple = (.45, .25, .20, .10)  # P(level 0), ..., P(level dmax)
    clean_power: float = 1.            # dirt levels removed by one Clean
    spawn_events_per_step: float = .18  # expected new-dirt events per step over the whole grid
    spawn_max: float = 1.
    dirt_weights: tuple = (1., .6, .3, 0.)  # size of a new-dirt event on a clean / low / medium / high cell
    dirt_hotspots: tuple = ()          # (row1, col1, row2, col2, factor): new dirt is factor times as likely there
    # Motion
    movement_success_probability: float = .8
    # Battery
    capacity: float = 100.
    initial_battery: tuple = (0., 100.)  # uniform per episode
    move_energy: float = .25
    clean_energy: float = .5
    stay_energy: float = .025
    charge_gain: float = 5.
    consumption_noise: float = .05     # consumption is multiplied by U(1-noise, 1+noise)
    discharge_rise: float = .25        # consumption grows linearly from 1 (full) to 1+rise (empty)
    charge_taper_start: float = .8     # full charging speed up to this state of charge
    charge_taper_floor: float = .3     # charging speed at 100%, as a fraction of charge_gain
    relocation_battery: float = 5.     # battery after being rescued to a dock
    # Reward
    move_cost: float = .005
    blocked_move_penalty: float = 0.
    stay_cost: float = 0.
    clean_cost: float = .1
    alpha_clean: float = 15.           # alpha_clean * removed / dmax
    waste_penalty: float = 2.          # Clean on a clean cell
    dock_clean_penalty: float = 2.
    charge_cost: float = .05
    full_charge_penalty: float = 2.
    away_charge_penalty: float = 5.    # Charge away from every dock
    relocation_cost: float = 1000.
    alpha_global: float = 20.          # -alpha_global * (remaining dirt fraction ** remaining_exponent)
    remaining_exponent: float = .5


def make_task(grid_size, energy_divisor=1.116, **overrides):
    """TaskConfig values for one grid size: the paper values, with any field overridden (None keeps the default).

    Sizes outside the paper follow the same rule as sizes 14 to 25: the energy per step is inversely
    proportional to the number of cleanable cells and the horizon is 11 steps per cleanable cell.
    energy_divisor compensates the extra consumption of the noisy, state-of-charge dependent battery
    (use 1 for the deterministic task).
    """
    task = {key: value for key, value in overrides.items() if value is not None}
    obstacles = task.get('obstacles', 'paper')
    docks = task.get('docks', ((1, 1),))
    dock_count = docks if isinstance(docks, int) else len(docks)
    if grid_size in PAPER_SIZES:
        move, horizon = PAPER_SIZES[grid_size]
    else:
        count = (round(.07 * grid_size ** 2) if obstacles == 'paper'
                 else obstacles if isinstance(obstacles, int) else len(obstacles))
        free = max(1, grid_size ** 2 - count - dock_count)
        move, horizon = round(45.25 / free, 8), max(100, int(round(11 * free, -2)))
    energies = dict(move_energy=move, clean_energy=2 * move, stay_energy=round(.1 * move, 8))
    for name, value in energies.items():
        task.setdefault(name, round(value / energy_divisor, 8))
    task.setdefault('max_steps', horizon)
    task.setdefault('dock_levels', min(3, max(1, grid_size - 1)))
    task['grid_size'] = grid_size
    return task


def connected(grid, obstacles):
    """True if every free cell can be reached from every other one with N/S/E/W moves."""
    free = grid * grid - len(obstacles)
    start = next(((r, c) for r in range(1, grid + 1) for c in range(1, grid + 1) if (r, c) not in obstacles), None)
    if start is None:
        return False
    seen, queue = {start}, deque([start])
    while queue:
        row, column = queue.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            cell = (row + dr, column + dc)
            if 1 <= cell[0] <= grid and 1 <= cell[1] <= grid and cell not in obstacles and cell not in seen:
                seen.add(cell)
                queue.append(cell)
    return len(seen) == free


def spread_obstacles(grid, count, rng, docks, candidates=40):
    """Single obstacles that never touch (not even diagonally), spread over the grid, away from the docks."""
    cells = [(r, c) for r in range(1, grid + 1) for c in range(1, grid + 1)
             if all(max(abs(r - a), abs(c - b)) > 1 for a, b in docks)]
    chosen, taken = [], set()

    def free(cell):
        return all((cell[0] + dr, cell[1] + dc) not in taken for dr in (-1, 0, 1) for dc in (-1, 0, 1))

    while len(chosen) < count:
        pool = [cell for cell in rng.sample(cells, min(candidates, len(cells))) if free(cell)]
        if not pool:
            if not any(free(cell) for cell in cells):
                raise ValueError(f'{count} non-touching obstacles do not fit on a {grid}x{grid} grid; '
                                 "use fewer or obstacle_placement='uniform'")
            continue
        cell = pool[0] if not chosen else max(pool, key=lambda q: min(
            (q[0] - a) ** 2 + (q[1] - b) ** 2 for a, b in chosen))
        chosen.append(cell)
        taken.add(cell)
    return set(chosen)


def uniform_obstacles(grid, count, rng, docks):
    """Obstacles on any cell except the docks, keeping every free cell reachable."""
    cells = [(r, c) for r in range(1, grid + 1) for c in range(1, grid + 1) if (r, c) not in docks]
    if count <= len(cells):
        for _ in range(100):
            chosen = set(rng.sample(cells, count))
            if connected(grid, chosen):
                return chosen
        chosen = set()  # dense layouts: add one obstacle at a time, in passes, while it keeps the grid connected
        order = rng.sample(cells, len(cells))
        added = True
        while added and len(chosen) < count:
            added = False
            for cell in order:
                if len(chosen) < count and cell not in chosen and connected(grid, chosen | {cell}):
                    chosen.add(cell)
                    added = True
        if len(chosen) == count:
            return chosen
    raise ValueError(f'{count} obstacles cannot be placed on a {grid}x{grid} grid with all free cells reachable')


class ArrayDirt:
    def __init__(self, values):
        self.keys = tuple(values)
        self.index = {p: i for i, p in enumerate(self.keys)}
        self.data = np.array(list(values.values()), dtype=float)

    def __getitem__(self, p):
        return self.data[self.index[p]]

    def __setitem__(self, p, value):
        self.data[self.index[p]] = value

    def values(self):
        return self.data

    def items(self):
        return zip(self.keys, self.data)

    def get(self, p, default=None):
        return self[p] if p in self.index else default


class StandaloneCleaningRobotEnv(gym.Env):
    ACTIONS = ('N', 'S', 'E', 'W', 'Clean', 'Charge', 'Stay')
    LOCAL_OFFSETS = ((0, 0), (-1, 0), (0, 1), (1, 0), (0, -1), (-1, -1), (-1, 1), (1, 1), (1, -1))
    DELTAS = ((-1, 0), (1, 0), (0, 1), (0, -1))

    def __init__(self, config=None):
        super().__init__()
        self.config = config or TaskConfig()
        c = self.config
        self._validate(c)
        self.rows = self.cols = c.grid_size
        self.max_steps = c.max_steps
        self.capacity = c.capacity
        self.dock_levels = c.grid_size - 1 if c.dock_levels == 'exact' else min(int(c.dock_levels), c.grid_size - 1)
        self.cells = [(r, col) for r in range(1, self.rows + 1) for col in range(1, self.cols + 1)]
        self.obstacles, self.docks = None, None
        self._build_layout(c.layout_seed * 1000 + c.grid_size, new_obstacles=True, new_docks=True)
        self.action_space = spaces.Discrete(7)
        self.observation_space = spaces.Box(-1, 1, (14,), dtype=np.float32)

    @staticmethod
    def _validate(c):
        if c.grid_size < 2 or c.max_steps < 1 or c.capacity <= 0:
            raise ValueError('Invalid grid, horizon or battery capacity')
        if c.dmax < 1 or c.dmax != int(c.dmax):
            raise ValueError('dmax must be a whole number of at least 1')
        if c.clean_power <= 0:
            raise ValueError('clean_power must be positive')
        if c.start_position not in ('dock', 'random') and not (
                isinstance(c.start_position, (tuple, list)) and len(c.start_position) == 2):
            raise ValueError("start_position must be 'dock', 'random' or (row, column)")
        for spot in c.dirt_hotspots:
            if (len(spot) != 5 or not (1 <= spot[0] <= spot[2] <= c.grid_size)
                    or not (1 <= spot[1] <= spot[3] <= c.grid_size) or spot[4] < 0):
                raise ValueError('A hotspot is (row1, col1, row2, col2, factor >= 0) inside the grid')
        if c.dock_levels != 'exact' and not 1 <= c.dock_levels <= max(1, c.grid_size - 1):
            raise ValueError("dock_levels must be 1 to grid_size-1, or 'exact'")
        if c.obstacle_placement not in ('spread', 'uniform'):
            raise ValueError("obstacle_placement must be 'spread' or 'uniform'")
        if isinstance(c.obstacles, int) and c.obstacles < 0:
            raise ValueError('The number of obstacles cannot be negative')
        if ((c.resample_obstacles and not isinstance(c.obstacles, int)) or
                (c.resample_docks and not isinstance(c.docks, int))):
            raise ValueError('Resampling needs a number of random obstacles or docks, not a fixed list')
        if not 0 <= c.movement_success_probability <= 1:
            raise ValueError('movement_success_probability must be in [0, 1]')
        if len(c.initial_battery) != 2 or not 0 <= c.initial_battery[0] <= c.initial_battery[1] <= c.capacity:
            raise ValueError('initial_battery must be (low, high) within [0, capacity]')
        if (len(c.initial_dirt_probs) != int(c.dmax) + 1 or min(c.initial_dirt_probs) < 0
                or not np.isclose(sum(c.initial_dirt_probs), 1)):
            raise ValueError('initial_dirt_probs must be dmax+1 probabilities that sum to one')
        if len(c.dirt_weights) != 4 or min(c.dirt_weights) < 0:
            raise ValueError('dirt_weights must be four nonnegative numbers')
        if not (0 <= c.consumption_noise < 1 and c.discharge_rise >= 0 and 0 < c.charge_taper_start < 1
                and 0 <= c.charge_taper_floor <= 1 and c.spawn_events_per_step >= 0 and c.spawn_max >= 0):
            raise ValueError('Invalid battery or dirt dynamics')
        if min(c.move_energy, c.clean_energy, c.stay_energy, c.charge_gain) < 0:
            raise ValueError('Energies must be nonnegative')
        if not 0 <= c.relocation_battery <= c.capacity or c.remaining_exponent <= 0:
            raise ValueError('Invalid relocation_battery or remaining_exponent')

    def _inside(self, cells, name):
        cells = [tuple(int(v) for v in cell) for cell in cells]
        if len(set(cells)) != len(cells) or any(not (1 <= r <= self.rows and 1 <= col <= self.cols) for r, col in cells):
            raise ValueError(f'{name} must be distinct cells inside the grid')
        return cells

    def _build_layout(self, seed, new_obstacles, new_docks):
        """(Re)draw docks and obstacles. Listed cells are taken as they are."""
        c = self.config
        n = c.grid_size
        fixed = None  # obstacles that are already decided
        if c.obstacles == 'paper':
            count = PAPER_OBSTACLE_COUNTS.get(n, round(.07 * n * n))
            fixed = (set(PAPER_LAYOUT_7) if n == 7 else self.obstacles if self.obstacles is not None
                     else spread_obstacles(n, count, random.Random(2026 * 1000 + n), [(1, 1)]))
        elif not isinstance(c.obstacles, int):
            fixed = set(self._inside(c.obstacles, 'obstacles'))
        elif not new_obstacles:
            fixed = self.obstacles

        if not isinstance(c.docks, int):
            docks = self._inside(c.docks, 'docks')
        elif new_docks:
            pool = [p for p in self.cells if fixed is None or p not in fixed]
            if not 1 <= c.docks <= len(pool):
                raise ValueError('Invalid number of docks')
            docks = random.Random(seed + 1).sample(pool, c.docks)
        else:
            docks = self.docks
        if not docks:
            raise ValueError('At least one dock is needed')

        start = None
        if c.start_position not in ('dock', 'random'):
            start = self._inside([c.start_position], 'start_position')[0]
        if fixed is None:
            keep = docks if start is None or start in docks else docks + [start]
            place = spread_obstacles if c.obstacle_placement == 'spread' else uniform_obstacles
            fixed = place(n, c.obstacles, random.Random(seed), keep)
        if set(docks) & fixed:
            raise ValueError(f'Dock on an obstacle: {sorted(set(docks) & fixed)}')
        if start in fixed:
            raise ValueError(f'start_position {start} is on an obstacle')
        if not connected(n, fixed):
            raise ValueError('Some free cells cannot be reached; move or remove obstacles')

        self.obstacles, self.docks = fixed, list(docks)
        self._dock_set = set(docks)
        self.dock = self.docks[0]
        self.start = self.dock if start is None else start  # not used when the start is random
        self.cleanable_cells = [p for p in self.cells if p not in self.obstacles and p not in self.docks]
        if not self.cleanable_cells:
            raise ValueError('No cell left to clean')
        self._spawn_probability = c.spawn_events_per_step / len(self.cleanable_cells)
        if c.dirt_hotspots:
            weight = np.ones(len(self.cleanable_cells))
            for row1, col1, row2, col2, factor in c.dirt_hotspots:
                for i, (row, col) in enumerate(self.cleanable_cells):
                    if row1 <= row <= row2 and col1 <= col <= col2:
                        weight[i] *= factor
            if not weight.sum():
                raise ValueError('The hotspots leave no cell where new dirt can appear')
            self._spawn_probability = c.spawn_events_per_step * weight / weight.sum()

    def _valid(self, p):
        return 1 <= p[0] <= self.rows and 1 <= p[1] <= self.cols and p not in self.obstacles

    def _nearest_dock(self):
        """Dock with the smallest Manhattan distance (obstacles ignored); ties go to the first listed."""
        if len(self.docks) == 1:
            return self.dock
        return min(self.docks, key=lambda d: abs(d[0] - self.pos[0]) + abs(d[1] - self.pos[1]))

    def _relative_dock(self):
        # East and north offsets to the nearest dock, rounded up to dock_levels steps per direction.
        dock = self._nearest_dock()
        delta = np.array([dock[1] - self.pos[1], self.pos[0] - dock[0]], dtype=float)
        return np.sign(delta) * np.ceil(self.dock_levels * np.abs(delta) / np.array([self.cols - 1, self.rows - 1]))

    def _obs(self):
        c = self.config
        row = (self.pos[0] - 1) * 2 / (self.rows - 1) - 1
        col = (self.pos[1] - 1) * 2 / (self.cols - 1) - 1
        battery = self.battery * 2 / c.capacity - 1
        local = []
        for dr, dc in self.LOCAL_OFFSETS:
            p = (self.pos[0] + dr, self.pos[1] + dc)
            status = 0. if not self._valid(p) else 1. if p in self._dock_set else 2. + self.dirt[p]
            local.append(2 * status / (2 + c.dmax) - 1)
        return np.array([row, col, battery, *local, *(self._relative_dock() / self.dock_levels)], dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        c = self.config
        if ((c.resample_obstacles and isinstance(c.obstacles, int)) or
                (c.resample_docks and isinstance(c.docks, int))):
            self._build_layout(int(self.np_random.integers(2 ** 31)), c.resample_obstacles, c.resample_docks)
        if c.start_position == 'random':
            free = [p for p in self.cells if p not in self.obstacles]
            self.pos = free[int(self.np_random.integers(len(free)))]
        else:
            self.pos = self.start
        self.battery = (float(c.initial_battery[0]) if c.initial_battery[0] == c.initial_battery[1]
                        else float(self.np_random.uniform(*c.initial_battery)))
        self.reset_battery = self.battery
        map_rng = np.random.default_rng(int(self.np_random.integers(2 ** 31)) if c.resample_dirt else c.map_seed)
        self.dirt = ArrayDirt({p: int(map_rng.choice(int(c.dmax) + 1, p=c.initial_dirt_probs)) for p in self.cleanable_cells})
        self.initial_dirt = float(self.dirt.data.sum())
        self.steps = 0
        self.depletions = 0
        return self._obs(), {'initial_dirt': self.initial_dirt, 'initial_battery': self.reset_battery}

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError('Action must be an integer in 0..6')
        a = int(action)
        c = self.config
        before = float(self.dirt.data.sum())
        factor = 1.
        if a != 5:  # consumption multiplier of this step, from the battery before the action
            factor = 1. + c.discharge_rise * (1. - self.battery / c.capacity)
            if c.consumption_noise > 0:
                factor *= self.np_random.uniform(1. - c.consumption_noise, 1. + c.consumption_noise)
        parts = dict(move=0., blocked_move=0., clean=0., charge=0., relocation=0., global_cleanliness=0., stay=0.)
        removed = 0.
        blocked = slipped = False
        if a < 4:
            dr, dc = self.DELTAS[a]
            target = (self.pos[0] + dr, self.pos[1] + dc)
            blocked = not self._valid(target)
            if not blocked:
                if c.movement_success_probability < 1:
                    slipped = self.np_random.random() >= c.movement_success_probability
                if not slipped:
                    self.pos = target
            parts['move'] = -c.move_cost
            if blocked:
                parts['blocked_move'] = -c.blocked_move_penalty
            self.battery = max(0., self.battery - factor * c.move_energy)
        elif a == 4:
            parts['clean'] = -c.clean_cost
            if self.pos in self._dock_set:
                parts['clean'] -= c.dock_clean_penalty
            elif self.dirt[self.pos] > 0:
                removed = min(self.dirt[self.pos], c.clean_power)
                self.dirt[self.pos] -= removed
                parts['clean'] += c.alpha_clean * removed / c.dmax
            else:
                parts['clean'] -= c.waste_penalty
            self.battery = max(0., self.battery - factor * c.clean_energy)
        elif a == 5:
            parts['charge'] = -c.charge_cost
            if self.pos not in self._dock_set:
                parts['charge'] -= c.away_charge_penalty
            elif self.battery >= c.capacity:
                parts['charge'] -= c.full_charge_penalty
            else:
                above = max(0., self.battery / c.capacity - c.charge_taper_start) / (1. - c.charge_taper_start)
                gain = c.charge_gain * (1. - (1. - c.charge_taper_floor) * above)
                self.battery = min(c.capacity, self.battery + gain)
        else:
            parts['stay'] = -c.stay_cost
            self.battery = max(0., self.battery - factor * c.stay_energy)
        depleted = self.battery == 0 and a != 5  # any non-Charge action that ends at battery 0
        if depleted:
            self.pos = self._nearest_dock()
            self.battery = float(c.relocation_battery)
            self.depletions += 1
            parts['relocation'] = -c.relocation_cost
        exogenous = 0.
        dirt = self.dirt.data
        if c.spawn_events_per_step > 0:
            hit = np.flatnonzero(self.np_random.random(dirt.size) < self._spawn_probability)
            if hit.size:
                old = dirt[hit]
                weight = np.asarray(c.dirt_weights)[np.where(old == 0, 0, np.where(old < .4 * c.dmax, 1,
                                                    np.where(old < .8 * c.dmax, 2, 3)))]
                new = np.minimum(old + weight * self.np_random.random(hit.size) * c.spawn_max, c.dmax)
                exogenous = float((new - old).sum())
                dirt[hit] = new
        after = float(self.dirt.data.sum())
        denominator = c.dmax * len(self.cleanable_cells)
        parts['global_cleanliness'] = -c.alpha_global * (after / denominator) ** c.remaining_exponent
        self.steps += 1
        terminated = bool(c.end_when_clean and after == 0)
        truncated = not terminated and self.steps >= self.max_steps
        return self._obs(), float(sum(parts.values())), terminated, truncated, {
            'action': self.ACTIONS[a], 'is_success': after == 0, 'total_dirt': after,
            'normalized_dirt': after / denominator, 'dirt_removed': removed, 'exogenous_added': exogenous,
            'reward_parts': parts, 'battery_depleted': depleted, 'manual_reset': depleted, 'blocked': blocked,
            'slipped': slipped,
            'clean_cell_fraction': int(np.count_nonzero(self.dirt.data == 0)) / len(self.cleanable_cells),
            'near_clean_cell_fraction': int(np.count_nonzero(self.dirt.data <= .05 * c.dmax)) / len(self.cleanable_cells)}


def evaluate_model(model, config, seeds, deterministic=True, policy_seed=4242):
    """Fixed ordered seed batch; callbacks preserve the training torch RNG."""
    envs = [StandaloneCleaningRobotEnv(config) for _ in seeds]
    obs = np.array([e.reset(seed=int(s))[0] for e, s in zip(envs, seeds)])
    rows = [dict(seed=int(s), initial_dirt=e.initial_dirt, final_dirt=e.initial_dirt,
                 success=e.initial_dirt == 0, steps=0, reward=0., depletions=0,
                 bumps=0, invalid_actions=0, last_clean_step=0,
                 **{a: 0 for a in e.ACTIONS}) for e, s in zip(envs, seeds)]
    active = np.ones(len(envs), dtype=bool)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(policy_seed)
        while active.any():
            idx = np.flatnonzero(active)
            actions, _ = model.predict(obs[idx], deterministic=deterministic)
            for i, a in zip(idx, actions):
                e, row = envs[i], rows[i]
                obs[i], r, term, trunc, info = e.step(a)
                row['reward'] += r
                row['steps'] += 1
                row['depletions'] += int(info['battery_depleted'])
                row['bumps'] += int(info['blocked'])
                row['invalid_actions'] += int(info['blocked'] or (int(a) == 4 and info['dirt_removed'] == 0) or
                                              (int(a) == 5 and info['reward_parts']['charge'] < -config.charge_cost))
                row[info['action']] += 1
                if info['dirt_removed']:
                    row['last_clean_step'] = row['steps']
                if term or trunc:
                    active[i] = False
                    row.update(final_dirt=sum(e.dirt.values()), success=sum(e.dirt.values()) == 0)
    for e in envs:
        e.close()
    n = sum(r['success'] for r in rows)
    metrics = dict(episodes=len(rows), successes=n, success_rate=n / len(rows),
                   mean_final_dirt=float(np.mean([r['final_dirt'] for r in rows])),
                   mean_steps=float(np.mean([r['steps'] for r in rows])),
                   mean_reward=float(np.mean([r['reward'] for r in rows])),
                   mean_depletions=float(np.mean([r['depletions'] for r in rows])),
                   depletion_free_success_rate=float(np.mean([r['success'] and not r['depletions'] for r in rows])),
                   deterministic_policy=deterministic, policy_seed=policy_seed,
                   failed_seeds=[r['seed'] for r in rows if not r['success']])
    return metrics, rows
