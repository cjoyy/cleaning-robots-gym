"""Replay the frozen PPO actor with independent local cleaning and dock overrides."""

from collections import Counter, deque
import json
from pathlib import Path
import sys

import torch

from imitate_stage1_planned_coverage import load_actor
from planned_stage1_coverage import load_environment, neighbors


def run(seed, config_path, source_path, weight_path, output):
    torch.set_num_threads(1)
    config_class, env_class = load_environment(source_path.read_text(encoding="utf-8"))
    values = json.loads(config_path.read_text(encoding="utf-8"))
    config = config_class(**values)
    assert config.observation_mode == "local" and config.stay_cost == 0
    geometry = env_class(config)
    dock, deltas = geometry.dock, geometry.DELTAS
    slots = [3 + geometry.LOCAL_OFFSETS.index(delta) for delta in deltas]
    cap = config.capacity
    move, clean, stay = (bounds[0] for bounds in
                         (config.move_energy, config.clean_energy, config.stay_energy))
    reserve = 1.
    reachable = set(geometry.cleanable_cells) | {dock}
    distance = {dock: 0}
    home_action = {}
    queue = deque([dock])
    while queue:
        cell = queue.popleft()
        for target in neighbors(cell, deltas):
            if target in reachable and target not in distance:
                distance[target] = distance[cell] + 1
                delta = cell[0] - target[0], cell[1] - target[1]
                home_action[target] = deltas.index(delta)
                queue.append(target)
    assert distance.keys() == reachable
    actor = load_actor(weight_path)
    dirt_threshold = 4 / (2 + config.dmax) - 1 + 1e-6

    def replay(dirt_rule=False, dock_rule=False, one_change=None, capture=False):
        env = env_class(config)
        obs, reset = env.reset(seed=config.map_seed)
        events = []
        visits = {dock}
        counts = Counter()
        first_zero = None
        last_clean = 0
        with torch.inference_mode():
            for step in range(1, config.max_steps + 1):
                logits = actor(torch.from_numpy(obs))
                original = action = int(logits.argmax())
                cell = (round((float(obs[0]) + 1) * (geometry.rows - 1) / 2) + 1,
                        round((float(obs[1]) + 1) * (geometry.cols - 1) / 2) + 1)
                battery = (float(obs[2]) + 1) * cap / 2
                targets = neighbors(cell, deltas)
                here_dirty = float(obs[3]) > dirt_threshold
                dirt = {i: round((float(obs[slot]) + 1) * (2 + config.dmax) / 2 - 2)
                        for i, slot in enumerate(slots) if float(obs[slot]) > dirt_threshold}
                reason = None
                if dirt_rule and not here_dirty and action < 4 and action not in dirt:
                    eligible = [i for i, units in dirt.items()
                                if battery >= move + units * clean + distance[targets[i]] * move + reserve]
                    if eligible:
                        action = max(eligible, key=lambda i: float(logits[i]))
                        reason = "visible_dirt"
                if dock_rule:
                    target = targets[action] if action < 4 and targets[action] in reachable else cell
                    cost = move if action < 4 else clean if action == 4 else stay if action == 6 else 0.
                    if battery < cost + move * distance[target] + reserve:
                        safe_action = 5 if cell == dock else home_action[cell]
                        if safe_action != action:
                            action, reason = safe_action, "dock_reserve"
                if one_change and step == one_change[0]:
                    assert cell == one_change[1] and action != one_change[2]
                    action, reason = one_change[2], "one_action"
                if reason:
                    counts[reason] += 1
                obs, _, term, trunc, info = env.step(action)
                visits.add(env.pos)
                if info["dirt_removed"]:
                    last_clean = step
                if first_zero is None and info["total_dirt"] == 0:
                    first_zero = step
                if capture:
                    events.append(dict(step=step, pos=cell, battery=battery,
                                       original=original, action=action, reason=reason,
                                       local_dirty_actions=list(dirt), current_dirty=here_dirty,
                                       remaining_dirt=info["total_dirt"],
                                       depletion=bool(info["battery_depleted"])))
                if term or trunc:
                    break
        assert step == config.max_steps
        result = dict(initial_dirt=reset["initial_dirt"], final_dirt=info["total_dirt"],
                      depletions=env.depletions, covered_cells=len(visits - {dock}),
                      first_zero_step=first_zero, last_clean_step=last_clean,
                      interventions=dict(counts), steps=step,
                      residual=[cell for cell, amount in env.dirt.items() if amount > 0])
        return result, events

    cases, trajectories = {}, {}
    for name, dirt, home in [("argmax", False, False), ("local_dirt", True, False),
                             ("dock_reserve", False, True), ("both", True, True)]:
        cases[name], trajectories[name] = replay(dirt, home, capture=True)
        print(seed, name, cases[name], flush=True)
    base = cases["argmax"]
    assert (base["final_dirt"], base["depletions"]) == {1: (1, 0), 2: (6, 0)}[seed]
    probes = []
    for cell in base["residual"]:
        approaches = []
        for row in trajectories["argmax"]:
            pos = row["pos"]
            delta = cell[0] - pos[0], cell[1] - pos[1]
            if delta not in deltas:
                continue
            action = deltas.index(delta)
            if action in row["local_dirty_actions"]:
                approaches.append((row, action))
        # Repeated identical snapshots add no evidence. Probe up to three distinct visits.
        seen = set()
        for row, action in approaches:
            key = row["pos"], round(row["battery"], 5), row["original"]
            if key in seen:
                continue
            seen.add(key)
            changed, _ = replay(one_change=(row["step"], row["pos"], action))
            probes.append(dict(target=cell, based_on=row, forced=geometry.ACTIONS[action],
                               final=changed))
            if len(seen) == 3:
                break

    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(json.dumps(dict(seed=seed, config=values, dock=dock,
                                                         dock_reserve=reserve, cases=cases,
                                                         one_action_probes=probes), indent=2))
    (output / "trajectories.json").write_text(json.dumps(trajectories))


if __name__ == "__main__":
    run(int(sys.argv[1]), *(Path(value) for value in sys.argv[2:]))
