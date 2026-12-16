"""Fit an actor margin on verified branches and audit the other seed's dock route."""

import argparse
import copy
import io
import json
import zipfile
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

import audit_stage1_14x14_policy_trajectory as audit


REPORT = audit.ROOT / 'reports/stage1_14x14_argmax_convergence'
LOGS = audit.ROOT / 'logs/kaggle/stage1_14x14_argmax_convergence'


def parent_model(seed):
    return next((LOGS / 'tail_actor' / f'seed{seed}').rglob('last_model.zip'))


def logits(state, obs):
    x = torch.as_tensor(np.asarray(obs), dtype=torch.float32)
    for layer in (0, 2):
        prefix = f'mlp_extractor.policy_net.{layer}'
        x = torch.tanh(F.linear(x, state[prefix + '.weight'], state[prefix + '.bias']))
    return F.linear(x, state['action_net.weight'], state['action_net.bias'])


def rollout(state, env, capture=False):
    history = []
    for step in range(env.steps + 1, env.config.max_steps + 1):
        obs = env._obs()
        with torch.no_grad():
            scores = logits(state, obs)
            chosen = int(scores.argmax())
        if capture:
            history.append((step, copy.deepcopy(env), chosen, scores.softmax(-1).tolist()))
        env.step(chosen)
    return {'dirt': float(env.dirt.data.sum()), 'depletions': env.depletions,
            'residual': [p for p, d in env.dirt.items() if d > 0]}, history


def replay(state, env, prefix=(), capture=False):
    # A forced prefix applies only to this diagnostic replay.
    start = env.steps
    for action in prefix[:env.config.max_steps - start]:
        env.step(action)
    return rollout(state, env, capture=capture)


def shortest_path(env, goal):
    queue = deque([(env.pos, [])])
    seen = {env.pos}
    while queue:
        pos, path = queue.popleft()
        if pos == goal:
            return path
        for action, (dr, dc) in enumerate(env.DELTAS):
            target = (pos[0] + dr, pos[1] + dc)
            if target not in seen and env._valid(target):
                seen.add(target)
                queue.append((target, path + [action]))
    raise RuntimeError(f'Unreachable destination: {goal}')


def save_actor(parent, output, state):
    payload = io.BytesIO()
    torch.save({name: value.detach() for name, value in state.items()}, payload)
    with zipfile.ZipFile(parent) as src, zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as dst:
        for name in src.namelist():
            dst.writestr(name, payload.getvalue() if name == 'policy.pth' else src.read(name))


def load_state(path):
    with zipfile.ZipFile(path) as archive:
        return torch.load(io.BytesIO(archive.read('policy.pth')), map_location='cpu', weights_only=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preserve-prefix', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    config_class, env_class = audit.load_environment()
    config = config_class(**json.loads((audit.SOURCE.parent / 'task.json').read_text()))

    def reset():
        env = env_class(config)
        env.reset(seed=config.map_seed)
        return env

    state6 = load_state(parent_model(6))
    end6, trace6 = replay(state6, reset(), capture=True)
    first_depletion = next(i for i, (_, env, _, _) in enumerate(trace6)
                           if i + 1 < len(trace6) and trace6[i + 1][1].depletions > env.depletions)
    feasible = []
    for step, env, chosen, probs in trace6[:first_depletion + 1]:
        route = shortest_path(env, env.dock)
        if env.pos != env.dock and env.battery >= len(route) * config.move_energy[0]:
            feasible.append((step, env, chosen, probs, route))
    dock_checks = []
    for step, env, chosen, probs, route in feasible[-5:]:
        forced = route + [5] * 10
        result, _ = replay(state6, copy.deepcopy(env), forced)
        dock_checks.append(dict(step=step, pos=env.pos, battery=env.battery,
                                chosen=env.ACTIONS[chosen], dock_moves=len(route),
                                toward_dock=env.ACTIONS[route[0]], probabilities=probs,
                                forced_return_and_charge=result))
    last = trace6[first_depletion][1]
    dock_audit = dict(argmax=end6, depletion_step=trace6[first_depletion][0],
                      location=last.pos, battery=last.battery,
                      action=last.ACTIONS[trace6[first_depletion][2]], dock_checks=dock_checks)
    (REPORT / 'seed6_dock_audit.json').write_text(json.dumps(dock_audit, indent=2))
    print('Seed 6', dock_audit, flush=True)

    parent = parent_model(9)
    state9 = load_state(parent)
    params = [value.requires_grad_() for name, value in state9.items()
              if 'policy_net.' in name or name.startswith('action_net.')]
    optimizer = torch.optim.Adam(params, lr=3e-5)
    results = []
    examples = {}
    for round_index in range(4):
        before, trace = replay(state9, reset(), capture=True)
        if before['dirt'] == before['depletions'] == 0:
            break
        branches = []
        seen = set()
        for step, env, chosen, _ in trace:
            for action, (dr, dc) in enumerate(env.DELTAS):
                pos = (env.pos[0] + dr, env.pos[1] + dc)
                key = (env.pos, pos)
                if pos not in before['residual'] or action == chosen or key in seen:
                    continue
                seen.add(key)
                outcome, _ = replay(state9, copy.deepcopy(env), [action])
                if outcome['dirt'] < before['dirt'] and outcome['depletions'] == 0:
                    branches.append((outcome['dirt'], step, env, [action]))
        if not branches:
            seen.clear()
            for step, env, chosen, _ in trace:
                for pos in before['residual']:
                    key = env.pos, pos
                    distance = sum(abs(a - b) for a, b in zip(env.pos, pos))
                    if key in seen or not 2 <= distance <= 3:
                        continue
                    seen.add(key)
                    route = shortest_path(env, pos)
                    if not 2 <= len(route) <= 3 or route[0] == chosen:
                        continue
                    outcome, _ = replay(state9, copy.deepcopy(env), route)
                    if outcome['dirt'] < before['dirt'] and outcome['depletions'] == 0:
                        branches.append((outcome['dirt'], step, env, route))
        if not branches:
            results.append(dict(round=round_index + 1, before=before, reason='no improving branch'))
            break
        probe_dirt, step, env, route = min(branches, key=lambda b: (b[0], len(b[3]), b[1]))
        branch = copy.deepcopy(env)
        for action in route:
            obs = branch._obs()
            examples[obs.tobytes()] = (obs, action)
            branch.step(action)
        anchor_trace = trace if args.preserve_prefix else trace[::4]
        anchors = np.asarray([snapshot._obs() for t, snapshot, _, _ in anchor_trace if t < step])
        with torch.no_grad():
            reference = logits(state9, anchors).softmax(-1) if len(anchors) else None
            if reference is not None:
                anchor_actions = reference.argmax(-1)
        inputs = np.stack([item[0] for item in examples.values()])
        targets = torch.tensor([item[1] for item in examples.values()])
        for _ in range(80):
            scores = logits(state9, inputs)
            positives = scores.gather(1, targets[:, None]).squeeze(1)
            rivals = scores.masked_fill(F.one_hot(targets, 7).bool(), -torch.inf).max(1).values
            loss = (0.15 + rivals - positives).clamp_min(0).mean()
            if reference is not None:
                anchor_scores = logits(state9, anchors)
                loss = loss + 5 * F.kl_div(anchor_scores.log_softmax(-1),
                                           reference, reduction='batchmean')
                if args.preserve_prefix:
                    preferred = anchor_scores.gather(1, anchor_actions[:, None]).squeeze(1)
                    competing = anchor_scores.masked_fill(
                        F.one_hot(anchor_actions, 7).bool(), -torch.inf).max(1).values
                    loss = loss + 5 * (competing - preferred + 0.001).clamp_min(0).max()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        after, _ = replay(state9, reset())
        row = dict(round=round_index + 1, before=before, after=after, step=step,
                   pos=env.pos, target=[env.ACTIONS[a] for a in route],
                   probe_dirt=probe_dirt, candidate_count=len(branches))
        results.append(row)
        print('Seed 9', row, flush=True)
    variant = 'branch_fit_prefix' if args.preserve_prefix else 'branch_fit'
    output = LOGS / variant / 'seed9' / 'last_model.zip'
    output.parent.mkdir(parents=True, exist_ok=True)
    save_actor(parent, output, state9)
    final, _ = replay(load_state(output), reset())
    audit.replay(9, 'branch_fit_last', output, final['dirt'], final['depletions'], config, env_class)
    (REPORT / f'seed9_{variant}.json').write_text(
        json.dumps(dict(rounds=results, final=final), indent=2))
    print('Verified last model', final, flush=True)


if __name__ == '__main__':
    main()
