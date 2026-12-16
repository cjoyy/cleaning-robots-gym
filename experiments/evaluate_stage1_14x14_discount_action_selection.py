"""Evaluate fixed last-model actors with controlled argmax/sampling mixtures."""

import argparse
from collections import Counter
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

import audit_stage1_14x14_policy_trajectory as audit


ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "reports/stage1_14x14_discount_3seed"
LOGS = ROOT / "logs/kaggle/stage1_14x14_discount_3seed"
EPSILONS = (0.0, 0.05, 0.1, 0.2, 0.5, 1.0)


def load_policy(path):
    with zipfile.ZipFile(path) as archive:
        state = torch.load(io.BytesIO(archive.read("policy.pth")),
                           map_location="cpu", weights_only=True)

    def predict(observation):
        x = torch.as_tensor(observation, dtype=torch.float32)
        with torch.no_grad():
            for layer in (0, 2):
                x = torch.tanh(torch.nn.functional.linear(
                    x, state[f"mlp_extractor.policy_net.{layer}.weight"],
                    state[f"mlp_extractor.policy_net.{layer}.bias"]))
            logits = torch.nn.functional.linear(
                x, state["action_net.weight"], state["action_net.bias"])
            probabilities = torch.softmax(logits, dim=0).numpy()
        return int(torch.argmax(logits).item()), probabilities

    return predict


def evaluate(policy, config, env_class, epsilon, action_seed):
    rng = np.random.default_rng(action_seed)
    env = env_class(config)
    observation, _ = env.reset(seed=config.map_seed)
    visits = {env.pos}
    actions = Counter()
    depletions = 0
    last_clean = 0
    for step in range(1, config.max_steps + 1):
        greedy, probabilities = policy(observation)
        if epsilon == 0:
            action = greedy
        else:
            # Draw on every step so the same seed provides comparable
            # candidate actions across epsilon settings.
            sampled = int(rng.choice(7, p=probabilities))
            action = sampled if rng.random() < epsilon else greedy
        observation, _, _, truncated, info = env.step(action)
        visits.add(env.pos)
        actions[info["action"]] += 1
        depletions += int(info["battery_depleted"])
        if info["dirt_removed"]:
            last_clean = step
        if truncated:
            break
    result = {"final_dirt": float(env.dirt.data.sum()),
              "depletions": depletions, "stay": actions["Stay"],
              "unique_cleanable_cells_visited": sum(p in visits for p in env.cleanable_cells),
              "last_clean_step": last_clean}
    env.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--output", default=str(REPORT / "action_selection_audit.json"))
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("episodes must be positive")
    torch.set_num_threads(1)
    config_class, env_class = audit.load_environment()
    config = config_class(**json.loads((audit.SOURCE.parent / "task.json").read_text()))
    rows = json.loads((REPORT / "batch.json").read_text())
    output = []
    for row in rows:
        slug = row["id"].split("/")[1]
        model = LOGS / row["variant"] / f"seed{row['seed']}" / "stage1_14x14_discount/14x14" / slug / "last_model.zip"
        policy = load_policy(model)
        for epsilon in EPSILONS:
            episodes = [evaluate(policy, config, env_class, epsilon, 10000 + i)
                        for i in range(args.episodes)]
            if epsilon == 0:
                assert all(ep["final_dirt"] == row["final_dirt"] and
                           ep["depletions"] == row["depletions"] for ep in episodes), row["id"]
            result = {"variant": row["variant"], "seed": row["seed"],
                      "epsilon": epsilon, "episodes": args.episodes,
                      "full_clean": sum(ep["final_dirt"] == 0 for ep in episodes),
                      "full_clean_without_depletion": sum(
                          ep["final_dirt"] == 0 and ep["depletions"] == 0 for ep in episodes),
                      "mean_final_dirt": float(np.mean([ep["final_dirt"] for ep in episodes])),
                      "mean_depletions": float(np.mean([ep["depletions"] for ep in episodes])),
                      "mean_stay": float(np.mean([ep["stay"] for ep in episodes])),
                      "mean_cleanable_cells_visited": float(np.mean(
                          [ep["unique_cleanable_cells_visited"] for ep in episodes])),
                      "episode_results": episodes}
            output.append(result)
            print(row["variant"], row["seed"], "epsilon", epsilon,
                  "clean", result["full_clean"], "/", args.episodes,
                  "clean_no_depletion", result["full_clean_without_depletion"],
                  "/", args.episodes, flush=True)
    Path(args.output).write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
