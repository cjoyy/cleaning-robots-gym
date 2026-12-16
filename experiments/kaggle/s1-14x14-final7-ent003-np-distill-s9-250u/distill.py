"""Fixed-budget behavior cloning of one successful rollout from a PPO last model."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from stable_baselines3 import PPO

from train import StandaloneCleaningRobotEnv, TaskConfig, evaluate_model


def evaluate(model, config):
    metrics, _ = evaluate_model(model, config, [config.map_seed])
    return {"remaining_dirt": metrics["mean_final_dirt"],
            "depletions": metrics["mean_depletions"],
            "reward": metrics["mean_reward"]}


def sample_successful_route(model, config, trial_seed):
    rng = np.random.default_rng(trial_seed)
    env = StandaloneCleaningRobotEnv(config)
    obs, _ = env.reset(seed=config.map_seed)
    examples = []
    depletions = 0
    for step in range(1, config.max_steps + 1):
        with torch.no_grad():
            tensor = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            probs = model.policy.get_distribution(tensor).distribution.probs.squeeze(0).cpu().numpy()
        action = int(rng.choice(7, p=probs))
        weight = 1.0
        if action < 4:
            dr, dc = env.DELTAS[action]
            target = (env.pos[0] + dr, env.pos[1] + dc)
            if target in env.dirt.index and env.dirt[target] > 0:
                weight = 5.0
        examples.append((obs.copy(), action, weight))
        obs, _, _, _, info = env.step(action)
        depletions += int(info["battery_depleted"])
        if info["total_dirt"] == 0:
            env.close()
            return examples if depletions == 0 else None
    env.close()
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--updates", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    args = parser.parse_args()
    torch.set_num_threads(1)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    config = TaskConfig(**json.loads(Path(args.config).read_text()))
    model_path = Path(args.model)
    model = PPO.load(model_path, device="cpu")
    model.policy.set_training_mode(False)
    baseline = evaluate(model, config)
    candidates = []
    started = time.perf_counter()
    for trial in range(args.trials):
        route = sample_successful_route(model, config, 10000 + trial)
        if route is not None:
            candidates.append((len(route), trial, route))
    if not candidates:
        raise RuntimeError("No zero-dirt, depletion-free demonstration found")
    length, chosen_trial, route = min(candidates, key=lambda item: (item[0], item[1]))
    observations = torch.as_tensor(np.stack([item[0] for item in route]), dtype=torch.float32)
    actions = torch.as_tensor([item[1] for item in route], dtype=torch.long)
    weights = torch.as_tensor([item[2] for item in route], dtype=torch.float32)
    actor = list(model.policy.mlp_extractor.policy_net.parameters()) + list(model.policy.action_net.parameters())
    critic = list(model.policy.mlp_extractor.value_net.parameters()) + list(model.policy.value_net.parameters())
    critic_digest_before = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in critic)).hexdigest()
    optimizer = torch.optim.Adam(actor, lr=args.learning_rate, eps=1e-5)
    rng = np.random.default_rng(args.seed)
    history = [{"update": 0, **baseline}]
    model.policy.set_training_mode(True)
    for update in range(1, args.updates + 1):
        indices = torch.as_tensor(rng.integers(0, length, size=args.batch_size), dtype=torch.long)
        _, log_prob, _ = model.policy.evaluate_actions(observations[indices], actions[indices])
        batch_weights = weights[indices]
        loss = -(batch_weights * log_prob).sum() / batch_weights.sum()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor, .5)
        optimizer.step()
        if update % 50 == 0 or update == args.updates:
            model.policy.set_training_mode(False)
            row = {"update": update, "imitation_loss": float(loss.item()), **evaluate(model, config)}
            history.append(row)
            print(row, flush=True)
            model.policy.set_training_mode(True)
    model.policy.set_training_mode(False)
    critic_digest_after = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in critic)).hexdigest()
    assert critic_digest_before == critic_digest_after, "Critic weights changed"
    output = Path(args.output_root) / "14x14" / args.run_name
    output.mkdir(parents=True, exist_ok=False)
    model.save(output / "last_model")
    manifest = {"method": "post_PPO_successful_rollout_distillation",
                "selection": "fixed 250 imitation updates; last model only",
                "seed": args.seed, "training_map_seed": config.map_seed,
                "parent_model": str(model_path),
                "parent_model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                "config": asdict(config), "trials": args.trials,
                "successful_depletion_free_trials": len(candidates),
                "chosen_trial": chosen_trial, "chosen_route_length": length,
                "updates": args.updates, "batch_size": args.batch_size,
                "learning_rate": args.learning_rate,
                "adjacent_dirt_move_weight": 5.0,
                "critic_unchanged": True,
                "training_seconds": time.perf_counter() - started}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output / "results.json").write_text(json.dumps({"baseline": baseline,
                                                       "final": history[-1],
                                                       "history": history}, indent=2) + "\n")
    print(f"Output: {output}; chosen route {length} steps; final {history[-1]}", flush=True)


if __name__ == "__main__":
    main()
