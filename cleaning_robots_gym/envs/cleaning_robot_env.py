from __future__ import annotations

from dataclasses import dataclass
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.envs.registration import register, registry
from cleaning_robots_gym.envs.rendering import CleaningRobotRenderer
from cleaning_robots_gym.utils.config import load_env_config as load_env_config
from cleaning_robots_gym.utils.config import resolve_env_config
from cleaning_robots_gym.utils.layouts import coordinate, grid_size, random_layout, validate_layout

Coord = Tuple[int, int]
ConfigDict = Dict[str, Any]

ENV_CONFIG_MAP = {
    "CleaningRobots-v0": "cleaning_robots_v0",
}


@dataclass(frozen=True)
class State:
    robot_pos: Coord
    battery: float
    dirt: Tuple[float, ...]
    obstacles: Tuple[Coord, ...]
    is_failure: bool = False


def register_env_variant(env_id: str, config_name: str) -> None:
    if env_id in registry:
        return
    register(
        id=env_id,
        entry_point="cleaning_robots_gym.envs.cleaning_robot_env:CleaningRobotEnv",
        kwargs={"config_name": config_name},
        max_episode_steps=500,
        order_enforce=False,
        disable_env_checker=True,
    )


def ensure_env_registered() -> None:
    for env_id, config_name in ENV_CONFIG_MAP.items():
        register_env_variant(env_id, config_name)


class CleaningRobotEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array", "ansi"], "render_fps": 8}

    ACTIONS = ["N", "S", "E", "W", "Stay", "Clean", "Charge"]
    ACTION_LABELS = {"N": "North", "S": "South", "E": "East", "W": "West",
                     "Stay": "Stay", "Clean": "Clean", "Charge": "Charge"}
    MOVE_ACTIONS = {"N", "S", "E", "W"}
    LOCAL_OFFSETS = ((0, 0), (-1, 0), (0, 1), (1, 0), (0, -1),
                     (-1, -1), (-1, 1), (1, 1), (1, -1))
    STATUS_BLOCKED = 0
    STATUS_DOCK = 1
    STATUS_CLEAN = 2

    def __init__(
        self,
        config: Optional[ConfigDict] = None,
        config_name: Optional[str] = None,
        config_path: Optional[str | Path] = None,
        render_mode: Optional[str] = None,
    ):
        if render_mode is not None and render_mode not in self.metadata.get("render_modes", []):
            raise ValueError(
                f"Invalid render_mode '{render_mode}'. "
                f"Supported modes: {self.metadata.get('render_modes', [])}"
            )
        self.render_mode = render_mode
        self.render_source = "External controller"
        self.render_layout = "Custom layout" if config is not None or config_path is not None else "Journal benchmark"

        self.config = resolve_env_config(config_name, config_path, config)
        if not isinstance(self.config.get("obstacle", {}), dict):
            raise ValueError("Obstacle configuration must be a mapping.")
        if self.config.get("obstacle", {}).get("mode") in ("random", "sampled"):
            self.render_layout = "Random layout"

        self.grid_rows, self.grid_cols = grid_size(self.config["grid_rows"], self.config["grid_cols"])
        self.battery_capacity = int(self.config.get("battery_capacity", 100))
        self.dirt_mode = str(self.config.get("dirt_mode", "discrete"))
        if self.dirt_mode not in {"discrete", "continuous"}:
            raise ValueError("dirt_mode must be 'discrete' or 'continuous'.")
        self.dmax = float(self.config.get("dmax", 1.0))
        self.continuous_battery = bool(self.config.get("continuous_battery", self.dirt_mode == "continuous"))
        self.charge_amount = int(self.config.get("charge_amount", 5))
        self._max_steps = int(self.config.get("max_steps", 500))
        self.random_seed = int(self.config.get("random_seed", 12345))

        self.cells: List[Coord] = [
            (x, y) for x in range(1, self.grid_rows + 1) for y in range(1, self.grid_cols + 1)
        ]
        self.cell_to_idx: Dict[Coord, int] = {cell: idx for idx, cell in enumerate(self.cells)}

        dock_cfg = self.config.get("dock_position", [1, 1])
        self.dock_pos = coordinate(dock_cfg, self.grid_rows, self.grid_cols)

        self._random_obstacles = False
        self.possible_obstacle_sets = self._build_possible_obstacle_sets(self.config.get("obstacle", {}))
        self.obstacles = self.possible_obstacle_sets[0]
        self._set_episode_obstacles(self.obstacles)
        self._dock_candidates = self._build_dock_candidates()

        self.p_move = float(self.config.get("p_move", 0.9))
        if not bool(self.config.get("stochastic_transition", True)):
            self.p_move = 1.0
        dirt_cfg = self.config.get("dirt_dynamics", {})
        self.rho = np.array(
            [
                float(dirt_cfg.get("rho0", self.config.get("rho0", 0.20))),
                float(dirt_cfg.get("rho1", self.config.get("rho1", 0.10))),
                float(dirt_cfg.get("rho2", self.config.get("rho2", 0.05))),
                0.0,
            ],
            dtype=float,
        )
        self.rho = np.clip(self.rho, 0.0, 1.0)
        if not bool(self.config.get("dirt_dynamic", True)):
            self.rho[:] = 0.0

        reward_cfg = self.config.get("rewards", {})
        self.move_cost = float(reward_cfg.get("move_cost", 1.0))
        self.clean_cost = float(reward_cfg.get("clean_cost", 2.0))
        self.waste_penalty = float(reward_cfg.get("waste_penalty", 4.0))
        self.dock_clean_penalty = float(reward_cfg.get("dock_clean_penalty", 8.0))
        self.charge_cost = float(reward_cfg.get("charge_cost", 1.0))
        self.full_charge_penalty = float(reward_cfg.get("full_charge_penalty", 5.0))
        self.away_charge_penalty = float(reward_cfg.get("away_charge_penalty", 10.0))
        self.stay_cost = float(reward_cfg.get("stay_cost", 2.0))
        self.clean_rewards = {
            1: float(reward_cfg.get("alpha_1", 8.0)),
            2: float(reward_cfg.get("alpha_2", 12.0)),
            3: float(reward_cfg.get("alpha_3", 16.0)),
        }
        self.charge_reward_scale = float(reward_cfg.get("alpha_charge", 0.8))
        self.global_clean_reward_scale = float(reward_cfg.get("alpha_global", 0.0))
        self.low_battery_threshold = int(reward_cfg.get("low_battery_threshold", 25))
        self.reloc_penalty = float(reward_cfg.get("reloc_penalty", reward_cfg.get("reset_penalty", 300.0)))
        self.return_weight = float(reward_cfg.get("lambda_return", 2.0))
        self.visible_dirt_reward = float(reward_cfg.get("visible_dirt_reward", 0.0))
        self.center_exploration_reward = float(reward_cfg.get("center_exploration_reward", 0.0))
        self.nearby_dirt_reward = float(reward_cfg.get("nearby_dirt_reward", 0.0))
        self.battery_return_margin = float(reward_cfg.get("battery_return_margin", 0.0))
        self.emergency_return_penalty = float(reward_cfg.get("emergency_return_penalty", 0.0))
        self.unvisited_cell_reward = float(reward_cfg.get("unvisited_cell_reward", 0.0))
        self.unfinished_dirt_penalty = float(reward_cfg.get("unfinished_dirt_penalty", 0.0))
        self.leave_dirty_penalty = float(reward_cfg.get("leave_dirty_penalty", 0.0))
        self.terminate_on_clean = bool(self.config.get("terminate_on_clean", False))
        self.clean_amount = float(self.config.get("clean_amount", 0.25 if self.dirt_mode == "continuous" else 1.0))
        self.clean_threshold = float(self.config.get("clean_threshold", 0.0))
        self.dirt_increment_mean = float(self.config.get("dirt_increment_mean", 0.0))
        if not bool(self.config.get("dirt_dynamic", True)):
            self.dirt_increment_mean = 0.0
        self.dirt_weights = {
            "clean": float(self.config.get("dirt_weight_clean", 0.0)),
            "low": float(self.config.get("dirt_weight_low", 1.0)),
            "medium": float(self.config.get("dirt_weight_medium", 1.5)),
            "high": float(self.config.get("dirt_weight_high", 2.0)),
        }
        q_cfg = self.config.get("initial_dirt_probs")
        if q_cfg:
            q = np.array([q_cfg.get(f"q{i}", 0.0) for i in range(4)], dtype=float)
            q_sum = float(np.sum(q))
            self.initial_dirt_probs = (q / q_sum) if q_sum > 0 else np.full(4, 0.25)
        else:
            self.initial_dirt_probs = np.full(4, 0.25)

        self.observation_space = self._build_observation_space()
        self.action_space = spaces.Discrete(len(self.ACTIONS))

        self._current_state: Optional[State] = None
        self._step_count = 0
        self._transition_cache: Dict[Tuple[State, str], List[Tuple[float, State, float]]] = {}
        self._renderer: CleaningRobotRenderer | None = None
        self._previous_robot_pos: Optional[Coord] = None
        self._previous_battery: Optional[int] = None
        self._previous_step_count: Optional[int] = None
        self._last_action_name: Optional[str] = None
        self._last_reward = 0.0
        self._episode_return = 0.0
        self._last_manual_reset = False
        self._last_boom_pos: Optional[Coord] = None
        self._last_move_case = "none"
        self._last_collision_pos: Optional[Coord] = None
        self._visited_cells: set[Coord] = set()

    def _build_possible_obstacle_sets(self, obstacle_cfg: ConfigDict) -> List[Tuple[Coord, ...]]:
        mode = obstacle_cfg.get("mode", "sampled")
        count = obstacle_cfg.get("count", 1)
        if mode == "fixed":
            if "positions" in obstacle_cfg:
                layouts = [obstacle_cfg["positions"]]
            else:
                layouts = [[obstacle_cfg.get("position", [self.grid_rows, self.grid_cols])]]
        elif mode in ("sampled", "random"):
            if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or not 0 <= count < len(self.cells):
                raise ValueError("Obstacle count must be between zero and grid area minus one.")
            self._obstacle_count = count
            if mode == "sampled" and "layouts" in obstacle_cfg:
                layouts = obstacle_cfg["layouts"]
            elif mode == "sampled" and "positions" in obstacle_cfg and count == 1:
                layouts = [[pos] for pos in obstacle_cfg["positions"]]
            else:
                self._random_obstacles = True
                # Initialization is independent of the episode RNG used at reset.
                return [random_layout(self.grid_rows, self.grid_cols, self.dock_pos,
                                      count, np.random.default_rng(self.random_seed))]
        else:
            raise ValueError(f"Unsupported obstacle mode: {mode}")

        valid_layouts: List[Tuple[Coord, ...]] = []
        for layout in layouts:
            unique = validate_layout(self.grid_rows, self.grid_cols, self.dock_pos, layout)
            if len(unique) != count and mode == "sampled":
                raise ValueError(f"Expected {count} obstacles, got {len(unique)}.")
            valid_layouts.append(unique)
        if not valid_layouts:
            raise ValueError("At least one obstacle layout must be provided.")
        return valid_layouts

    def _build_dock_candidates(self) -> list[Coord] | None:
        dock = self.config.get("dock", {})
        if dock.get("mode") != "random":
            return None

        positions = dock.get("positions") or self.cells
        candidates = [coordinate(pos, self.grid_rows, self.grid_cols) for pos in positions]
        if not self._random_obstacles:
            candidates = [
                pos for pos in candidates
                if any(pos not in layout for layout in self.possible_obstacle_sets)
            ]
        if not candidates:
            raise ValueError("Random dock placement requires at least one unobstructed candidate.")
        return candidates

    def _reset_layout(self) -> None:
        if self._dock_candidates is not None:
            self.dock_pos = self._dock_candidates[int(self.np_random.integers(len(self._dock_candidates)))]
            self._transition_cache.clear()

        if self._random_obstacles:
            obstacles = random_layout(
                self.grid_rows, self.grid_cols, self.dock_pos, self._obstacle_count, self.np_random
            )
            self._transition_cache.clear()
        else:
            layouts = self.possible_obstacle_sets
            if self._dock_candidates is not None:
                layouts = [layout for layout in layouts if self.dock_pos not in layout]
            obstacles = layouts[int(self.np_random.integers(len(layouts)))]
        self._set_episode_obstacles(obstacles)

    def _build_observation_space(self) -> spaces.Box:
        local_view_size = 9
        local_low = [-2] * local_view_size if self.dirt_mode == "continuous" else [0] * local_view_size
        local_high = [self.dmax] * local_view_size if self.dirt_mode == "continuous" else [5] * local_view_size
        low = [0, 0, 0] + local_low + [-3, -3]
        # Position is represented relative to the grid dimensions so a policy
        # trained on one grid size sees the same [0, 1] range at deployment.
        high = [1, 1, self.battery_capacity] + local_high + [3, 3]
        return spaces.Box(
            low=np.array(low, dtype=np.float32),
            high=np.array(high, dtype=np.float32),
            dtype=np.float32,
        )

    def _set_episode_obstacles(self, obstacles: Tuple[Coord, ...]) -> None:
        self.obstacles = tuple(sorted(obstacles))
        self.obstacle_set = set(self.obstacles)
        self.traversable_cells = [cell for cell in self.cells if cell not in self.obstacle_set]
        self.variable_cells = [cell for cell in self.cells if cell != self.dock_pos and cell not in self.obstacle_set]

    def _make_state(
        self,
        robot_pos: Coord,
        battery: float,
        dirt: Tuple[float, ...],
        obstacles: Optional[Tuple[Coord, ...]] = None,
        is_failure: bool = False,
    ) -> State:
        if is_failure:
            return self._failure_state()
        obstacles = self.obstacles if obstacles is None else tuple(sorted(obstacles))
        obstacle_set = set(obstacles)
        if robot_pos not in self.cells:
            raise ValueError(f"Robot position {robot_pos} is outside the grid.")
        if robot_pos in obstacle_set:
            raise ValueError("Robot cannot overlap with obstacle.")
        if len(dirt) != len(self.cells):
            raise ValueError("Dirt tuple length must match number of grid cells.")

        dirt_list = list(dirt)
        dirt_list[self.cell_to_idx[self.dock_pos]] = 0
        for obstacle in obstacles:
            dirt_list[self.cell_to_idx[obstacle]] = 0

        return State(
            robot_pos=robot_pos,
            battery=float(np.clip(battery, 0, self.battery_capacity)),
            dirt=tuple(float(level) for level in dirt_list) if self.dirt_mode == "continuous"
            else tuple(int(level) for level in dirt_list),
            obstacles=obstacles,
            is_failure=False,
        )

    @staticmethod
    def _failure_state() -> State:
        return State((0, 0), 0, tuple(), tuple(), True)

    def _is_inside(self, coord: Coord) -> bool:
        x, y = coord
        return 1 <= x <= self.grid_rows and 1 <= y <= self.grid_cols

    def enumerate_all_states(self) -> List[State]:
        if self._random_obstacles:
            raise ValueError("Exact state enumeration requires fixed or explicitly listed layouts.")
        all_states: List[State] = []
        for obstacles in self.possible_obstacle_sets:
            obstacle_set = set(obstacles)
            traversable = [cell for cell in self.cells if cell not in obstacle_set]
            variable = [cell for cell in self.cells if cell != self.dock_pos and cell not in obstacle_set]
            for robot_pos in traversable:
                for battery in range(self.battery_capacity + 1):
                    for dirt_levels in np.ndindex(*(4 for _ in variable)):
                        dirt = [0] * len(self.cells)
                        for cell, level in zip(variable, dirt_levels):
                            dirt[self.cell_to_idx[cell]] = int(level)
                        all_states.append(self._make_state(robot_pos, battery, tuple(dirt), obstacles))
        return all_states

    def _state_to_obs(self, state: State) -> np.ndarray:
        if state.is_failure:
            return np.zeros(self.observation_space.shape, dtype=np.float32)

        x, y = state.robot_pos
        z = self._adjacent_status_vector(state)
        rd_x, rd_y = self._scaled_relative_dock_distance(state.robot_pos)
        row = (x - 1) / max(self.grid_rows - 1, 1)
        col = (y - 1) / max(self.grid_cols - 1, 1)
        return np.array(
            [row, col, state.battery, *z, rd_x, rd_y],
            dtype=np.float32,
        )

    def _adjacent_status_vector(self, state: State) -> List[int]:
        x, y = state.robot_pos
        positions = [(x + dx, y + dy) for dx, dy in self.LOCAL_OFFSETS]
        return [self._cell_status(pos, state) for pos in positions]

    def _cell_status(self, pos: Coord, state: State) -> int:
        if not self._is_inside(pos) or pos in set(state.obstacles):
            return -1 if self.dirt_mode == "continuous" else self.STATUS_BLOCKED
        if pos == self.dock_pos:
            return -2 if self.dirt_mode == "continuous" else self.STATUS_DOCK
        if self.dirt_mode == "continuous":
            return float(state.dirt[self.cell_to_idx[pos]])
        return self.STATUS_CLEAN + int(state.dirt[self.cell_to_idx[pos]])

    def _scaled_relative_dock_distance(self, pos: Coord) -> Tuple[int, int]:
        dx = self.dock_pos[0] - pos[0]
        dy = self.dock_pos[1] - pos[1]
        return (
            self._scale_relative_distance(dx, max(self.grid_rows - 1, 1)),
            self._scale_relative_distance(dy, max(self.grid_cols - 1, 1)),
        )

    @staticmethod
    def _scale_relative_distance(delta: int, denominator: int) -> int:
        if delta == 0:
            return 0
        return int(np.sign(delta) * np.ceil(3.0 * abs(delta) / denominator))

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        if seed is None and self._np_random is None:
            seed = self.random_seed
        super().reset(seed=seed)
        self._reset_layout()

        if "initial_battery" in self.config:
            battery = float(np.clip(self.config["initial_battery"], 0, self.battery_capacity))
        else:
            battery = float(self.np_random.uniform(0.0, self.battery_capacity)) if self.continuous_battery else int(self.np_random.integers(0, self.battery_capacity + 1))
        dirt = [0] * len(self.cells)
        fixed_dirt = self.config.get("initial_dirt_levels")
        if fixed_dirt is not None:
            for entry in fixed_dirt:
                if len(entry) != 3:
                    raise ValueError("initial_dirt_levels entries must be [row, column, level].")
                cell = (int(entry[0]), int(entry[1]))
                if cell not in self.variable_cells:
                    raise ValueError(f"Initial dirt cell must be cleanable: {cell}")
                upper = self.dmax if self.dirt_mode == "continuous" else 3
                dirt[self.cell_to_idx[cell]] = float(np.clip(entry[2], 0, upper))
        elif self.dirt_mode == "continuous":
            for cell in self.variable_cells:
                dirt[self.cell_to_idx[cell]] = float(self.np_random.uniform(0.0, self.dmax))
        else:
            for cell in self.variable_cells:
                dirt[self.cell_to_idx[cell]] = int(self.np_random.choice([0, 1, 2, 3], p=self.initial_dirt_probs))

        initial_pos = self.dock_pos
        if self.config.get("initial_position") == "random":
            start_cells = [cell for cell in self.traversable_cells if cell != self.dock_pos]
            if not start_cells:
                raise ValueError("Random initial position requires at least one free non-dock cell.")
            initial_pos = start_cells[int(self.np_random.integers(0, len(start_cells)))]
        self._current_state = self._make_state(initial_pos, battery, tuple(dirt), self.obstacles)
        self._visited_cells = {initial_pos}
        self._step_count = 0
        self._previous_robot_pos = None
        self._previous_battery = None
        self._previous_step_count = None
        self._last_action_name = None
        self._last_reward = 0.0
        self._episode_return = 0.0
        self._last_manual_reset = False
        self._last_boom_pos = None
        self._last_move_case = "none"
        self._last_collision_pos = None
        if self.render_mode == "human":
            self.render()
        return self._state_to_obs(self._current_state), {}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        if self._current_state is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")
        if not isinstance(action, (int, np.integer)):
            raise TypeError(f"Action must be int, got {type(action)}")
        if action < 0 or action >= len(self.ACTIONS):
            raise ValueError(f"Invalid action {action}. Must be in [0, {len(self.ACTIONS) - 1}]")

        action_name = self.ACTIONS[int(action)]
        previous_state = self._current_state
        self._previous_battery = previous_state.battery
        self._previous_step_count = self._step_count
        next_state, reward, manual_reset, boom_pos, move_case, collision_pos = self._step_mpi(self._current_state, action_name)
        self._current_state = next_state
        if not next_state.is_failure:
            self._set_episode_obstacles(next_state.obstacles)
            if next_state.robot_pos in self.variable_cells:
                self._visited_cells.add(next_state.robot_pos)
        self._step_count += 1
        self._previous_robot_pos = None if previous_state.is_failure else previous_state.robot_pos
        self._last_action_name = action_name
        self._last_reward = float(reward)
        self._episode_return += float(reward)
        self._last_manual_reset = bool(manual_reset)
        self._last_boom_pos = boom_pos
        self._last_move_case = move_case
        self._last_collision_pos = collision_pos

        terminated = next_state.is_failure or (
            self.terminate_on_clean
            and not next_state.is_failure
            and sum(next_state.dirt) == 0
        )
        truncated = self._step_count >= self._max_steps
        info = {
            "requested_action": action_name,
            "action": action_name,
            "state": next_state,
            "battery": next_state.battery,
            "total_dirt": sum(next_state.dirt) if not next_state.is_failure else 0,
            "at_dock": next_state.robot_pos == self.dock_pos if not next_state.is_failure else False,
            "obstacles": list(next_state.obstacles) if not next_state.is_failure else [],
            "battery_depleted": bool(manual_reset),
            "manual_reset": bool(manual_reset),
            "move_case": move_case,
            "collision_pos": collision_pos,
            "global_clean_reward": self._global_clean_reward(previous_state, next_state),
        }
        if self.render_mode == "human":
            self.render()
        return self._state_to_obs(next_state), reward, terminated, truncated, info

    def _step_mpi(self, state: State, action: str) -> Tuple[State, float, bool, Optional[Coord], str, Optional[Coord]]:
        if state.is_failure:
            return self._failure_state(), 0.0, False, None, "none", None

        battery_after = self._next_battery(state, action)
        clean_dirt = self._apply_cleaning(state.dirt, state.robot_pos, action, state.obstacles)
        dirt_next = self._sample_dirt_spontaneous_evolution(clean_dirt, state.obstacles)

        movement_outcomes = self._movement_outcomes(state.robot_pos, action, state.obstacles)
        move_probs = np.array([prob for prob, _, _ in movement_outcomes], dtype=float)
        move_probs /= move_probs.sum()
        move_idx = int(self.np_random.choice(len(movement_outcomes), p=move_probs))
        _, next_pos, move_case = movement_outcomes[move_idx]
        collision_pos = self._target_for_action(state.robot_pos, action) if move_case == "bump" else None

        manual_reset = (battery_after == 0) and (next_pos != self.dock_pos)
        boom_pos = next_pos if manual_reset else None
        final_pos = self.dock_pos if manual_reset else next_pos
        next_state = self._make_state(final_pos, battery_after, dirt_next, state.obstacles)
        reward = self._reward(
            state=state,
            action=action,
            next_state=next_state,
            move_case=move_case,
            old_distance=self._dock_distance_score(state.robot_pos),
            manual_reset=manual_reset,
            intermediate_dirt=clean_dirt,
        )
        return next_state, float(reward), bool(manual_reset), boom_pos, move_case, collision_pos

    def _get_transition_distribution(self, state: State, action: str) -> List[Tuple[float, State, float]]:
        if state.is_failure:
            return [(1.0, self._failure_state(), 0.0)]

        cache_key = (state, action)
        if cache_key in self._transition_cache:
            return self._transition_cache[cache_key]

        battery_after = self._next_battery(state, action)
        clean_dirt = self._apply_cleaning(state.dirt, state.robot_pos, action, state.obstacles)
        dirt_dist = self._dirt_spontaneous_evolution(clean_dirt, state.obstacles)

        outcomes: List[Tuple[float, State, float]] = []
        old_distance = self._dock_distance_score(state.robot_pos)
        for move_prob, next_pos, move_case in self._movement_outcomes(state.robot_pos, action, state.obstacles):
            for dirt_next, dirt_prob in dirt_dist.items():
                manual_reset = (battery_after == 0) and (next_pos != self.dock_pos)
                final_pos = self.dock_pos if manual_reset else next_pos
                next_state = self._make_state(final_pos, battery_after, dirt_next, state.obstacles)
                reward = self._reward(
                    state=state,
                    action=action,
                    next_state=next_state,
                    move_case=move_case,
                    old_distance=old_distance,
                    manual_reset=manual_reset,
                    intermediate_dirt=clean_dirt,
                )
                outcomes.append((move_prob * dirt_prob, next_state, reward))

        total_prob = sum(prob for prob, _, _ in outcomes)
        result = [(prob / total_prob, next_state, reward) for prob, next_state, reward in outcomes]
        self._transition_cache[cache_key] = result
        return result

    def _next_battery(self, state: State, action: str) -> float:
        if self.continuous_battery:
            move_consumption = float(self.config.get("move_consumption", 1.0))
            clean_consumption = float(self.config.get("clean_consumption", 2.0))
            charge_amount = float(self.config.get("charge_amount", 5.0))
        else:
            move_consumption = 1.0
            clean_consumption = 2.0
            charge_amount = float(self.charge_amount)
        if action == "Charge":
            if state.robot_pos == self.dock_pos:
                return min(state.battery + charge_amount, self.battery_capacity)
            return state.battery
        if action == "Clean":
            return max(state.battery - clean_consumption, 0.0)
        if action == "Stay":
            stay_consumption = float(self.config.get("stay_consumption", move_consumption))
            return max(state.battery - stay_consumption, 0.0)
        return max(state.battery - move_consumption, 0.0)

    def _movement_outcomes(
        self,
        pos: Coord,
        action: str,
        obstacles: Tuple[Coord, ...],
    ) -> List[Tuple[float, Coord, str]]:
        if action not in self.MOVE_ACTIONS:
            return [(1.0, pos, "none")]

        x, y = pos
        if action == "N":
            target = (x - 1, y)
        elif action == "S":
            target = (x + 1, y)
        elif action == "E":
            target = (x, y + 1)
        else:
            target = (x, y - 1)

        if not self._is_inside(target) or target in set(obstacles):
            return [(1.0, pos, "bump")]
        return [(self.p_move, target, "success"), (1.0 - self.p_move, pos, "slip")]

    def _target_for_action(self, pos: Coord, action: str) -> Coord:
        x, y = pos
        if action == "N":
            return (x - 1, y)
        if action == "S":
            return (x + 1, y)
        if action == "E":
            return (x, y + 1)
        if action == "W":
            return (x, y - 1)
        return pos

    def _apply_cleaning(
        self,
        dirt: Tuple[float, ...],
        robot_pos: Coord,
        action: str,
        obstacles: Tuple[Coord, ...],
    ) -> Tuple[int, ...]:
        if action != "Clean" or robot_pos == self.dock_pos or robot_pos in set(obstacles):
            return dirt
        idx = self.cell_to_idx[robot_pos]
        out = list(dirt)
        if self.dirt_mode == "continuous":
            out[idx] = max(float(out[idx]) - self.clean_amount, 0.0)
        else:
            out[idx] = max(int(out[idx]) - 1, 0)
        return tuple(out)

    def _dirt_spontaneous_evolution(self, dirt: Tuple[float, ...], obstacles: Tuple[Coord, ...]) -> Dict[Tuple[float, ...], float]:
        if self.dirt_mode == "continuous":
            raise NotImplementedError("Exact transition enumeration is unavailable for continuous dirt.")
        dist: Dict[Tuple[int, ...], float] = {dirt: 1.0}
        variable_cells = [cell for cell in self.cells if cell != self.dock_pos and cell not in set(obstacles)]
        for cell in variable_cells:
            idx = self.cell_to_idx[cell]
            next_dist: Dict[Tuple[int, ...], float] = {}
            for current_dirt, prob in dist.items():
                level = int(current_dirt[idx])
                for next_level, trans_prob in self._tile_transition_probs(level).items():
                    mod = list(current_dirt)
                    mod[idx] = next_level
                    mod_t = tuple(mod)
                    next_dist[mod_t] = next_dist.get(mod_t, 0.0) + prob * trans_prob
            dist = next_dist

        final: Dict[Tuple[int, ...], float] = {}
        for current_dirt, prob in dist.items():
            mod = list(current_dirt)
            mod[self.cell_to_idx[self.dock_pos]] = 0
            for obstacle in obstacles:
                mod[self.cell_to_idx[obstacle]] = 0
            mod_t = tuple(mod)
            final[mod_t] = final.get(mod_t, 0.0) + prob
        return final

    def _sample_dirt_spontaneous_evolution(
        self,
        dirt: Tuple[float, ...],
        obstacles: Tuple[Coord, ...],
    ) -> Tuple[float, ...]:
        if self.dirt_mode == "continuous":
            out = list(dirt)
            obstacle_set = set(obstacles)
            for cell in self.variable_cells:
                if cell in obstacle_set or cell == self.dock_pos:
                    continue
                idx = self.cell_to_idx[cell]
                level = float(out[idx])
                if level <= 0.0:
                    weight = self.dirt_weights["clean"]
                elif level < 0.4 * self.dmax:
                    weight = self.dirt_weights["low"]
                elif level < 0.8 * self.dmax:
                    weight = self.dirt_weights["medium"]
                else:
                    weight = self.dirt_weights["high"]
                increment = (
                    self.np_random.exponential(self.dirt_increment_mean) * weight
                    if self.dirt_increment_mean > 0.0 and weight > 0.0 else 0.0
                )
                out[idx] = min(self.dmax, level + increment)
            return tuple(float(x) for x in out)
        obstacle_set = set(obstacles)
        out = list(dirt)
        for cell in self.cells:
            if cell == self.dock_pos or cell in obstacle_set:
                out[self.cell_to_idx[cell]] = 0
                continue
            idx = self.cell_to_idx[cell]
            level = int(out[idx])
            if level in {0, 1, 2} and self.np_random.random() < float(self.rho[level]):
                out[idx] = level + 1
        return tuple(out)

    def _tile_transition_probs(self, level: int) -> Dict[int, float]:
        if level in {0, 1, 2}:
            return {level: 1.0 - float(self.rho[level]), level + 1: float(self.rho[level])}
        return {3: 1.0}

    def _reward(
        self,
        state: State,
        action: str,
        next_state: State,
        move_case: str,
        old_distance: int,
        manual_reset: bool = False,
        intermediate_dirt: Optional[Tuple[float, ...]] = None,
    ) -> float:
        reward = 0.0
        reward += self._global_clean_reward(state, next_state)

        if action in self.MOVE_ACTIONS:
            reward -= self.move_cost
        elif action == "Clean":
            if self.dirt_mode == "continuous" and state.robot_pos != self.dock_pos:
                dirt_before = float(state.dirt[self.cell_to_idx[state.robot_pos]])
                dirt_after_clean = float((intermediate_dirt or state.dirt)[self.cell_to_idx[state.robot_pos]])
                if dirt_before > self.clean_threshold:
                    removed = max(0.0, dirt_before - dirt_after_clean)
                    alpha_clean = float(self.config.get("alpha_clean", self.clean_rewards.get(1, 30.0)))
                    reward += alpha_clean * (removed / max(self.dmax, 1e-9)) - self.clean_cost
                else:
                    reward -= self.clean_cost + self.waste_penalty
            elif state.robot_pos == self.dock_pos:
                reward -= self.clean_cost + self.dock_clean_penalty
            else:
                dirt_level = int(state.dirt[self.cell_to_idx[state.robot_pos]])
                if dirt_level > 0:
                    reward += self.clean_rewards[dirt_level] - self.clean_cost
                else:
                    reward -= self.clean_cost + self.waste_penalty
        elif action == "Charge":
            if state.robot_pos == self.dock_pos:
                if state.battery >= self.battery_capacity:
                    reward -= self.charge_cost + self.full_charge_penalty
                else:
                    reward -= self.charge_cost
            else:
                reward -= self.charge_cost + self.away_charge_penalty
        elif action == "Stay":
            reward -= self.stay_cost

        if manual_reset or next_state.is_failure:
            reward -= self.reloc_penalty

        return float(reward)

    def _global_clean_reward(self, state: State, next_state: State) -> float:
        """Reward change in total dirt across all cleanable cells.

        Dirt is represented by the environment's discrete levels 0..3 in
        this implementation, so the normalization uses D_max=3.  The term
        is based on the transition delta, avoiding a repeated penalty merely
        because a map contains dirt.
        """
        if state.is_failure or next_state.is_failure:
            return 0.0
        cleanable_count = max(1, len(self.variable_cells))
        d_max = self.dmax if self.dirt_mode == "continuous" else 3.0
        dirt_before = float(sum(state.dirt))
        dirt_after = float(sum(next_state.dirt))
        reward = float(
            self.global_clean_reward_scale
            * (dirt_before - dirt_after)
            / (d_max * cleanable_count)
        )
        # Auxiliary completion term grouped with the global-clean component.
        # It is applied at the horizon only and does not change the observation.
        if self._step_count + 1 >= self._max_steps and dirt_after > 0:
            reward -= self.unfinished_dirt_penalty * dirt_after
        return reward

    def _dock_distance_score(self, pos: Coord) -> int:
        rd_x, rd_y = self._scaled_relative_dock_distance(pos)
        return abs(rd_x) + abs(rd_y)

    def _shortest_path_distance(self, start: Coord) -> int:
        """Return obstacle-aware Manhattan path length from start to dock."""
        if start == self.dock_pos:
            return 0
        queue = deque([(start, 0)])
        visited = {start}
        while queue:
            pos, distance = queue.popleft()
            x, y = pos
            for candidate in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if candidate == self.dock_pos:
                    return distance + 1
                if (
                    self._is_inside(candidate)
                    and candidate not in self.obstacle_set
                    and candidate not in visited
                ):
                    visited.add(candidate)
                    queue.append((candidate, distance + 1))
        return self.grid_rows * self.grid_cols

    def render(self):
        if self.render_mode is None:
            return None
        if self._renderer is None:
            self._renderer = CleaningRobotRenderer()
        return self._renderer.render(self)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


VacuumCleaningEnv = CleaningRobotEnv
