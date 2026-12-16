"""Replay saved PPO actor weights without importing Stable Baselines3."""
import ast
from collections import Counter
from dataclasses import dataclass
import io
import json
from pathlib import Path
import zipfile

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'kaggle/s1-14x14-final7-ent003-np-s0-40m/train.py'
LOGS = ROOT / 'logs/kaggle/stage1_14x14_final7_numpy_10seed'
REPORT = ROOT / 'reports/stage1_14x14_final7_numpy_10seed'

def load_environment():
    tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef)
               and node.name in ('TaskConfig', 'ArrayDirt', 'StandaloneCleaningRobotEnv')]
    namespace = {'np': np, 'gym': gym, 'spaces': spaces, 'dataclass': dataclass}
    exec(compile(ast.Module(body=classes, type_ignores=[]), str(SOURCE), 'exec'), namespace)
    return namespace['TaskConfig'], namespace['StandaloneCleaningRobotEnv']

def load_actor(path, skip_stay=False, rng=None):
    with zipfile.ZipFile(path) as archive:
        state = torch.load(io.BytesIO(archive.read('policy.pth')),
                           map_location='cpu', weights_only=True)
    def predict(obs):
        x = torch.as_tensor(obs, dtype=torch.float32)
        with torch.no_grad():
            for layer in (0, 2):
                x = torch.tanh(torch.nn.functional.linear(
                    x, state[f'mlp_extractor.policy_net.{layer}.weight'],
                    state[f'mlp_extractor.policy_net.{layer}.bias']))
            logits = torch.nn.functional.linear(
                x, state['action_net.weight'], state['action_net.bias'])
        if skip_stay:
            logits[6] = -float('inf')
        if rng is not None:
            probabilities = torch.softmax(logits, dim=0).numpy()
            return int(rng.choice(7, p=probabilities))
        return int(torch.argmax(logits).item())
    return predict

def replay(seed, label, model_path, expected_dirt, expected_depletions, task_config, env_class,
           stochastic_seed=None):
    env = env_class(task_config)
    obs, reset_info = env.reset(seed=task_config.map_seed)
    actor = load_actor(model_path, skip_stay=label.endswith('_no_stay'),
                       rng=np.random.default_rng(stochastic_seed) if stochastic_seed is not None else None)
    visits = Counter({env.pos: 1})
    last_visit = {env.pos: 0}
    actions = Counter()
    first_clean = last_clean = 0
    cleans = 0
    battery_depletions = 0
    first_zero = None
    reward_total = 0.
    for step in range(1, task_config.max_steps + 1):
        action = actor(obs)
        obs, reward, _, truncated, info = env.step(action)
        reward_total += reward
        actions[info['action']] += 1
        visits[env.pos] += 1
        last_visit[env.pos] = step
        if info['dirt_removed']:
            first_clean = first_clean or step
            last_clean = step
            cleans += 1
        battery_depletions += int(info['battery_depleted'])
        if info['total_dirt'] == 0 and first_zero is None:
            first_zero = step
        if truncated:
            break
    residual = [{'cell': list(p), 'dirt': float(d), 'visits': visits[p],
                 'last_visit': last_visit.get(p)}
                for p, d in env.dirt.items() if d > 0]
    final_dirt = float(env.dirt.data.sum())
    if expected_dirt is not None:
        assert final_dirt == expected_dirt, (seed, label, final_dirt, expected_dirt)
    if expected_depletions is not None:
        assert battery_depletions == expected_depletions, (seed, label, battery_depletions, expected_depletions)
    result = {'seed': seed, 'model': label, 'initial_dirt': reset_info['initial_dirt'],
              'final_dirt': final_dirt, 'depletions': battery_depletions,
              'reward': reward_total, 'first_clean_step': first_clean,
              'last_clean_step': last_clean, 'first_zero_step': first_zero,
              'steps_without_clean_at_end': task_config.max_steps - last_clean,
              'unique_cells_visited': len(visits), 'actions': dict(actions),
              'residual': residual}
    env.close()
    return result

def main():
    torch.set_num_threads(1)
    config_class, env_class = load_environment()
    config = config_class(**json.loads((SOURCE.parent / 'task.json').read_text(encoding='utf-8')))
    cases = [(2, 'last_model', 1, 0),
             (4, 'checkpoint_15001600', 0, 0), (4, 'last_model', 2, 0),
             (6, 'last_model', 2, 0),
             (7, 'checkpoint_25001984', 0, 0), (7, 'last_model', 1, 0),
             (9, 'checkpoint_05001216', 0, 0), (9, 'last_model', 5, 1),
             (4, 'last_model_no_stay', None, None),
             (6, 'last_model_no_stay', None, None),
             (9, 'last_model_no_stay', None, None)]
    output = []
    for seed, label, dirt, depletion in cases:
        filename = 'last_model' if label.endswith('_no_stay') else label
        path = next((LOGS / f'seed{seed}').rglob(f'{filename}.zip'))
        row = replay(seed, label, path, dirt, depletion, config, env_class)
        output.append(row)
        print(seed, label, 'dirt', row['final_dirt'], 'depl', row['depletions'],
              'last_clean', row['last_clean_step'], 'unique', row['unique_cells_visited'],
              'actions', row['actions'], 'residual', row['residual'])
    (REPORT / 'trajectory_audit.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
    sampled = []
    for seed in (2, 4, 6, 7, 9):
        path = next((LOGS / f'seed{seed}').rglob('last_model.zip'))
        rows = [replay(seed, 'last_model_sampled', path, None, None, config, env_class,
                       stochastic_seed=10000 + trial) for trial in range(20)]
        sampled.append({'seed': seed, 'episodes': len(rows),
                        'successes_without_depletion': sum(r['final_dirt'] == 0 and r['depletions'] == 0 for r in rows),
                        'mean_final_dirt': float(np.mean([r['final_dirt'] for r in rows])),
                        'mean_depletions': float(np.mean([r['depletions'] for r in rows]))})
    (REPORT / 'stochastic_audit.json').write_text(json.dumps(sampled, indent=2), encoding='utf-8')
    print('stochastic last-model audit:', sampled)

if __name__ == '__main__':
    main()
