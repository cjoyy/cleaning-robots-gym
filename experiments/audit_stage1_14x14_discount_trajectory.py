"""Replay the nine discount-ablation last models and diagnose missed cells."""

from collections import Counter
import json
from pathlib import Path

import torch

import audit_stage1_14x14_policy_trajectory as audit


ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "reports/stage1_14x14_discount_3seed"
LOGS = ROOT / "logs/kaggle/stage1_14x14_discount_3seed"


def replay(path, config, env_class, skip_stay):
    env = env_class(config)
    obs, reset_info = env.reset(seed=config.map_seed)
    actor = audit.load_actor(path, skip_stay=skip_stay)
    actions = Counter()
    visits = Counter({env.pos: 1})
    positions = [env.pos]
    depletions = 0
    last_clean = 0
    longest_stay = 0
    current_stay = 0
    longest_stay_position = None
    for step in range(1, config.max_steps + 1):
        action = actor(obs)
        if action == 6:
            current_stay += 1
            if current_stay > longest_stay:
                longest_stay = current_stay
                longest_stay_position = env.pos
        else:
            current_stay = 0
        obs, _, _, truncated, info = env.step(action)
        actions[info["action"]] += 1
        visits[env.pos] += 1
        positions.append(env.pos)
        depletions += int(info["battery_depleted"])
        if info["dirt_removed"]:
            last_clean = step
        if truncated:
            break
    residual = []
    for pos, dirt in env.dirt.items():
        if dirt <= 0:
            continue
        visible_steps = sum(max(abs(location[0] - pos[0]), abs(location[1] - pos[1])) <= 1
                            for location in positions[:-1])
        visible_after_last_clean = sum(
            max(abs(location[0] - pos[0]), abs(location[1] - pos[1])) <= 1
            for location in positions[last_clean:-1])
        residual.append({"cell": list(pos), "dirt": float(dirt), "visits": visits[pos],
                         "visible_steps": visible_steps,
                         "visible_steps_after_last_clean": visible_after_last_clean,
                         "minimum_manhattan_distance": min(
                             abs(location[0] - pos[0]) + abs(location[1] - pos[1])
                             for location in positions)})
    result = {
        "initial_dirt": reset_info["initial_dirt"],
        "final_dirt": float(env.dirt.data.sum()),
        "depletions": depletions,
        "last_clean_step": last_clean,
        "steps_after_last_clean": config.max_steps - last_clean,
        "unique_cleanable_cells_visited": sum(visits[cell] > 0 for cell in env.cleanable_cells),
        "cleanable_cells": len(env.cleanable_cells),
        "unique_cells_after_last_clean": len(set(positions[last_clean:])),
        "most_visited_cells_after_last_clean": [
            {"cell": list(pos), "visits": count}
            for pos, count in Counter(positions[last_clean:]).most_common(5)],
        "actions": dict(actions),
        "longest_stay_streak": longest_stay,
        "longest_stay_position": list(longest_stay_position) if longest_stay_position else None,
        "residual": residual,
        "residual_cells_never_visited": sum(cell["visits"] == 0 for cell in residual),
    }
    env.close()
    return result


def main():
    torch.set_num_threads(1)
    config_class, env_class = audit.load_environment()
    config = config_class(**json.loads((audit.SOURCE.parent / "task.json").read_text()))
    rows = json.loads((REPORT / "batch.json").read_text())
    output = []
    for row in rows:
        slug = row["id"].split("/")[1]
        folder = LOGS / row["variant"] / f"seed{row['seed']}" / "stage1_14x14_discount/14x14" / slug
        model = folder / "last_model.zip"
        assert model.exists(), model
        normal = replay(model, config, env_class, skip_stay=False)
        assert normal["final_dirt"] == row["final_dirt"], row["id"]
        assert normal["depletions"] == row["depletions"], row["id"]
        without_stay = replay(model, config, env_class, skip_stay=True)
        result = {"id": row["id"], "variant": row["variant"], "seed": row["seed"],
                  "argmax": normal, "no_stay_counterfactual": without_stay}
        output.append(result)
        print(row["variant"], row["seed"], "dirt", normal["final_dirt"],
              "stay", normal["actions"].get("Stay", 0),
              "last_clean", normal["last_clean_step"],
              "unvisited_residual", normal["residual_cells_never_visited"],
              "no_stay_dirt", without_stay["final_dirt"], flush=True)
    (REPORT / "trajectory_audit.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
