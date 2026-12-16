"""Run a stateless, topology-informed coverage baseline on the Stage 1 simulator."""

import ast
from collections import Counter, deque
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import gymnasium as gym
import numpy as np


def load_environment(source):
    tree = ast.parse(source)
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef)
               and node.name in {"TaskConfig", "ArrayDirt", "StandaloneCleaningRobotEnv"}]
    namespace = {"np": np, "gym": gym, "spaces": gym.spaces, "dataclass": dataclass}
    exec(compile(ast.Module(body=classes, type_ignores=[]), "ppo_environment.py", "exec"), namespace)
    return namespace["TaskConfig"], namespace["StandaloneCleaningRobotEnv"]


def neighbors(cell, deltas):
    row, col = cell
    return [(row + dr, col + dc) for dr, dc in deltas]


def make_cycle(adjacency, removable):
    from ortools.sat.python import cp_model

    cells = sorted(adjacency)
    index = {cell: i for i, cell in enumerate(cells)}
    model = cp_model.CpModel()
    arcs = []
    choices = {}
    omitted = {}
    for cell in cells:
        for target in adjacency[cell]:
            choices[cell, target] = edge = model.new_bool_var(f"{cell}->{target}")
            arcs.append((index[cell], index[target], edge))
        if cell in removable:
            omitted[cell] = skip = model.new_bool_var(f"skip {cell}")
            arcs.append((index[cell], index[cell], skip))
    model.add_circuit(arcs)
    if removable:
        model.add_exactly_one(omitted.values())
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 90
    solver.parameters.num_search_workers = 4
    solver.parameters.random_seed = 2026
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"Could not build coverage cycle: {solver.status_name(status)}")
    successor = {cell: target for (cell, target), edge in choices.items() if solver.value(edge)}
    spur = next((cell for cell, skip in omitted.items() if solver.value(skip)), None)
    return successor, spur


def make_policy(env, plan=None):
    config = env.config
    dock = env.dock
    cells = set(env.cleanable_cells) | {dock}
    deltas = env.DELTAS
    adjacency = {cell: [p for p in neighbors(cell, deltas) if p in cells] for cell in cells}
    if plan is None:
        parity = Counter((r + c) % 2 for r, c in cells)
        removable = ({cell for cell in cells - {dock}
                      if sum(cell) % 2 == max(parity, key=parity.get)}
                     if len(cells) % 2 else set())
        successor, spur = make_cycle(adjacency, removable)
        access = None
        if spur is not None:
            # Sweep the extra cell of an odd-sized grid as a local detour.
            access = min(set(adjacency[spur]) - {dock})
            successor[spur] = access
        plan = {"successor": [[*cell, *target] for cell, target in sorted(successor.items())],
                "spur": spur, "spur_access": access, "dock_reserve": 1.0}
    else:
        successor = {(r, c): (rr, cc) for r, c, rr, cc in plan["successor"]}
        spur = tuple(plan["spur"]) if plan["spur"] else None
        access = tuple(plan["spur_access"]) if plan["spur_access"] else None
        assert set(successor) == cells
        assert all(target in adjacency[cell] for cell, target in successor.items())

    queue = deque([dock])
    distance = {dock: 0}
    toward_dock = {}
    while queue:
        cell = queue.popleft()
        for target in adjacency[cell]:
            if target not in distance:
                distance[target] = distance[cell] + 1
                toward_dock[target] = cell
                queue.append(target)

    energy_move = config.move_energy[0]
    energy_clean = config.clean_energy[0]
    reserve = plan["dock_reserve"]

    def delta(start, end):
        return end[0] - start[0], end[1] - start[1]

    def dirty(obs, offset):
        clean_status = 4 / (2 + config.dmax) - 1
        return float(obs[3 + env.LOCAL_OFFSETS.index(offset)]) > clean_status + 1e-6

    def decision(obs):
        # The observation is the only per-step input. These tables use only static geometry.
        row = round((float(obs[0]) + 1) * (env.rows - 1) / 2) + 1
        col = round((float(obs[1]) + 1) * (env.cols - 1) / 2) + 1
        cell = row, col
        battery = (float(obs[2]) + 1) * config.capacity / 2
        if cell == dock and battery < config.capacity - 1e-5:
            return 5, "charge"
        if cell != dock and dirty(obs, (0, 0)):
            if battery >= reserve + energy_move * distance[cell] + energy_clean:
                return 4, "clean"
            return deltas.index(delta(cell, toward_dock[cell])), "return"
        target = successor[cell]
        if cell == access and dirty(obs, delta(cell, spur)):
            target = spur
        if cell != dock and battery < reserve + energy_move * (distance[target] + 1):
            return deltas.index(delta(cell, toward_dock[cell])), "return"
        return deltas.index(delta(cell, target)), "sweep"

    def choose(obs, *, explain=False):
        action, rule = decision(obs)
        return (action, rule) if explain else action

    return choose, plan


def main(source_path, config_path, out):
    source = Path(source_path).read_text(encoding="utf-8")
    config_text = Path(config_path).read_text(encoding="utf-8")
    config_class, env_class = load_environment(source)
    config_values = json.loads(config_text)
    config = config_class(**config_values)
    assert config.observation_mode == "local" and config.stay_cost == 0
    env = env_class(config)
    started = perf_counter()
    choose, plan = make_policy(env)
    plan_seconds = perf_counter() - started
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps(plan, indent=2))
    obs, reset = env.reset(seed=config.map_seed)
    assert obs.shape == (14,)
    total_reward = 0.
    visited = {env.pos}
    actions = Counter()
    trace = []
    first_zero = None
    for step in range(1, config.max_steps + 1):
        action = choose(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        actions[info["action"]] += 1
        visited.add(env.pos)
        trace.append(dict(step=step, pos=env.pos, battery=round(env.battery, 8),
                          dirt=info["total_dirt"], action=info["action"],
                          depletion=bool(info["battery_depleted"]), blocked=bool(info["blocked"])))
        if first_zero is None and info["total_dirt"] == 0:
            first_zero = step
        if terminated or truncated:
            break
    assert step == config.max_steps
    result = dict(config=config_values, dock=env.dock, initial_dirt=reset["initial_dirt"],
                  final_dirt=info["total_dirt"], depletions=env.depletions, first_zero_step=first_zero,
                  steps=step, visited_cleanable=len(visited - {env.dock}),
                  cleanable=len(env.cleanable_cells), actions=dict(actions),
                  blocked=sum(row["blocked"] for row in trace),
                  min_battery=min(row["battery"] for row in trace), reward=total_reward,
                  plan_seconds=plan_seconds, runtime_seconds=perf_counter() - started,
                  source_sha256=sha256(source.encode()).hexdigest(),
                  config_sha256=sha256(config_text.encode()).hexdigest())
    (out / "results.json").write_text(json.dumps(result, indent=2))
    (out / "trajectory.json").write_text(json.dumps(trace))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
