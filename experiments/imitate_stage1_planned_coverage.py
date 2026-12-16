"""Compare PPO decisions with fixed coverage and test actor-only imitation."""

from collections import Counter
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from planned_stage1_coverage import load_environment, make_policy


def load_actor(path):
    actor = nn.Sequential(nn.Linear(14, 128), nn.Tanh(), nn.Linear(128, 128),
                          nn.Tanh(), nn.Linear(128, 7))
    weights = torch.load(path, map_location="cpu", weights_only=True)
    sources = ("mlp_extractor.policy_net.0", "mlp_extractor.policy_net.2", "action_net")
    actor.load_state_dict({f"{i}.{part}": weights[f"{prefix}.{part}"]
                           for i, prefix in zip((0, 2, 4), sources)
                           for part in ("weight", "bias")})
    return actor


def expert_dataset(actor, make_env, choose, *, teacher_probability=0., rng=None, audit=False):
    env = make_env()
    obs, reset = env.reset(seed=env.config.map_seed)
    records = []
    observations, labels = [], []
    decisions, disagreements, first = Counter(), Counter(), {}
    visited = {env.pos}
    first_zero = None
    for step in range(1, env.config.max_steps + 1):
        expert_action, rule = choose(obs, explain=True)
        with torch.no_grad():
            logits = actor(torch.from_numpy(obs))
            student_action = int(logits.argmax())
        actions = env.ACTIONS
        action = expert_action if teacher_probability == 1 or (
            teacher_probability and rng.random() < teacher_probability) else student_action
        decisions[rule] += 1
        if student_action != expert_action:
            disagreements[rule] += 1
            if audit:
                probabilities = logits.softmax(0)
                visible_dirty_moves = [actions[i] for i, (dr, dc) in enumerate(env.DELTAS)
                                       if float(obs[3 + env.LOCAL_OFFSETS.index((dr, dc))])
                                       > 4 / (2 + env.config.dmax) - 1 + 1e-6]
                keys = [rule]
                if expert_action < 4 and actions[expert_action] in visible_dirty_moves:
                    keys.append("expert_move_to_visible_dirt")
                for key in keys:
                    first.setdefault(key, dict(step=step, pos=env.pos, battery=env.battery,
                                               expert=actions[expert_action],
                                               actor=actions[student_action],
                                               expert_probability=float(probabilities[expert_action]),
                                               actor_probability=float(probabilities[student_action]),
                                               visible_dirty_moves=visible_dirty_moves,
                                               dirt_before=float(env.dirt.data.sum())))
        observations.append(obs.copy())
        labels.append(expert_action)
        obs, _, terminated, truncated, info = env.step(action)
        visited.add(env.pos)
        if first_zero is None and info["total_dirt"] == 0:
            first_zero = step
        if audit:
            records.append(dict(step=step, pos=env.pos, battery=env.battery,
                                dirt=info["total_dirt"], expert=actions[expert_action],
                                actor=actions[student_action], executed=actions[action],
                                rule=rule, depletion=bool(info["battery_depleted"])))
        if terminated or truncated:
            break
    assert step == env.config.max_steps
    summary = dict(initial_dirt=reset["initial_dirt"], final_dirt=info["total_dirt"],
                   depletions=env.depletions, first_zero_step=first_zero, steps=step,
                   covered_cells=len(visited - {env.dock}), decisions=dict(decisions),
                   disagreements=dict(disagreements), first_disagreements=first,
                   action_match=sum(decisions.values()) - sum(disagreements.values()),
                   residual=[list(cell) for cell, dirt in env.dirt.items() if dirt])
    return (np.stack(observations), np.asarray(labels)), summary, records


def fit(actor, optimizer, batches, updates, rng):
    observations = torch.from_numpy(np.concatenate([x for x, _ in batches]))
    labels = torch.from_numpy(np.concatenate([y for _, y in batches]))
    for _ in range(updates):
        indices = rng.integers(0, len(labels), size=256)
        loss = nn.functional.cross_entropy(actor(observations[indices]), labels[indices])
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), .5)
        optimizer.step()
    return float(loss)


def run(seed, config_path, source_path, plan_path, weight_path, output):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    config_text = config_path.read_text(encoding="utf-8")
    source_text = source_path.read_text(encoding="utf-8")
    config_cls, env_cls = load_environment(source_text)
    config = config_cls(**json.loads(config_text))
    assert config.observation_mode == "local" and config.stay_cost == 0

    def make_env():
        return env_cls(config)

    plan_text = plan_path.read_text(encoding="utf-8")
    choose, _ = make_policy(make_env(), json.loads(plan_text))
    actor = load_actor(weight_path)
    started = perf_counter()
    _, original, original_trace = expert_dataset(actor, make_env, choose, audit=True)
    assert (original["final_dirt"], original["depletions"]) == {1: (1, 0), 2: (6, 0)}[seed]
    demo, expert, _ = expert_dataset(actor, make_env, choose, teacher_probability=1., audit=True)
    assert (expert["final_dirt"], expert["depletions"], expert["first_zero_step"]) == (0, 0, 501)
    optimizer = torch.optim.Adam(actor.parameters(), lr=3e-4, eps=1e-5)
    history = []
    for updates in (500, 1000, 1500, 2000):
        loss = fit(actor, optimizer, [demo], 500, rng)
        _, summary, _ = expert_dataset(actor, make_env, choose)
        history.append(dict(updates=updates, loss=loss, **summary))
        print(f"seed {seed} fixed demonstration {updates}: {summary['final_dirt']} dirt, "
              f"{summary['depletions']} depletions", flush=True)
    _, cloning, clone_trace = expert_dataset(actor, make_env, choose, audit=True)
    _, clone_teacher, _ = expert_dataset(actor, make_env, choose, teacher_probability=1., audit=True)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(actor.state_dict(), output / "cloned_actor_last.pth")

    aggregation = None
    aggregated_trace = None
    aggregation_history = []
    if cloning["final_dirt"] or cloning["depletions"]:
        # Recovery arm: label states the learner actually visits, with a fixed
        # teacher-mixing schedule. Evaluate the last update, independently of BC.
        batches = [demo]
        for i, probability in enumerate((.5, .25, .1, .05, 0., 0.), start=1):
            for mixing in (probability, 0.):
                batch, _, _ = expert_dataset(actor, make_env, choose,
                                              teacher_probability=mixing, rng=rng)
                batches.append(batch)
            loss = fit(actor, optimizer, batches, 500, rng)
            _, summary, _ = expert_dataset(actor, make_env, choose)
            aggregation_history.append(dict(round=i, extra_updates=i * 500, loss=loss,
                                            teacher_probability=probability, **summary))
            print(f"seed {seed} aggregated round {i}: {summary['final_dirt']} dirt, "
                  f"{summary['depletions']} depletions", flush=True)
        _, aggregation, aggregated_trace = expert_dataset(actor, make_env, choose, audit=True)
        torch.save(actor.state_dict(), output / "aggregated_actor_last.pth")

    report = dict(seed=seed, config=json.loads(config_text), original=original,
                  teacher=expert, cloning_last=cloning, cloning_on_teacher=clone_teacher,
                  cloning_history=history, aggregation_last=aggregation,
                  aggregation_history=aggregation_history,
                  source_sha256=hashlib.sha256(source_text.encode()).hexdigest(),
                  plan_sha256=hashlib.sha256(plan_text.encode()).hexdigest(),
                  parent_weights_sha256=hashlib.sha256(weight_path.read_bytes()).hexdigest(),
                  runtime_seconds=perf_counter() - started)
    (output / "results.json").write_text(json.dumps(report, indent=2))
    (output / "trajectories.json").write_text(json.dumps(dict(original=original_trace,
                                                              cloning=clone_trace,
                                                              aggregation=aggregated_trace)))


if __name__ == "__main__":
    import sys

    run(int(sys.argv[1]), *(Path(value) for value in sys.argv[2:]))
