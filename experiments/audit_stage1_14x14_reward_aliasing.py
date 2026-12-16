"""Inspect why an argmax policy can choose Stay despite residual-dirt penalty."""
import copy
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

import audit_stage1_14x14_policy_trajectory as audit

def probabilities(model_path, observation):
    with zipfile.ZipFile(model_path) as archive:
        state = torch.load(io.BytesIO(archive.read('policy.pth')),
                           map_location='cpu', weights_only=True)
    x = torch.as_tensor(observation, dtype=torch.float32)
    with torch.no_grad():
        for layer in (0, 2):
            x = torch.tanh(torch.nn.functional.linear(
                x, state[f'mlp_extractor.policy_net.{layer}.weight'],
                state[f'mlp_extractor.policy_net.{layer}.bias']))
        logits = torch.nn.functional.linear(
            x, state['action_net.weight'], state['action_net.bias'])
        probs = torch.softmax(logits, dim=0)
    return [float(x) for x in probs]

def inspect(seed, last_clean, config, env_class):
    path = next((audit.LOGS / f'seed{seed}').rglob('last_model.zip'))
    actor = audit.load_actor(path)
    env = env_class(config)
    obs, _ = env.reset(seed=config.map_seed)
    stay_positions = {}
    snapshot = None
    snapshot_step = None
    for step in range(1, config.max_steps + 1):
        action = actor(obs)
        if action == 6:
            stay_positions[env.pos] = stay_positions.get(env.pos, 0) + 1
            if step > last_clean and snapshot is None:
                snapshot = copy.deepcopy(env)
                snapshot_step = step
        obs, _, _, _, _ = env.step(action)
    assert snapshot is not None
    baseline_obs = snapshot._obs()
    cleaned = copy.deepcopy(snapshot)
    cleaned.dirt.data[:] = 0
    same_obs = bool(np.array_equal(baseline_obs, cleaned._obs()))
    clean_step = copy.deepcopy(cleaned)
    _, clean_stay_reward, _, _, _ = clean_step.step(6)
    action_probs = probabilities(path, baseline_obs)
    alternatives = []
    for action in range(7):
        candidate = copy.deepcopy(snapshot)
        _, reward, _, _, info = candidate.step(action)
        alternatives.append({'action': env.ACTIONS[action], 'reward': reward,
                             'position_after': list(candidate.pos),
                             'dirt_after': info['total_dirt'],
                             'global_penalty': info['reward_parts']['global_cleanliness'],
                             'blocked': info['blocked']})
    return {'seed': seed, 'step': snapshot_step, 'position': list(snapshot.pos),
            'battery': snapshot.battery, 'residual_dirt': float(snapshot.dirt.data.sum()),
            'same_observation_if_remote_dirt_removed': same_obs,
            'all_clean_stay_reward': clean_stay_reward,
            'all_clean_argmax_action': env.ACTIONS[actor(cleaned._obs())],
            'argmax_action': env.ACTIONS[int(np.argmax(action_probs))],
            'action_probabilities': dict(zip(env.ACTIONS, action_probs)),
            'stay_positions': [{'cell': list(p), 'count': n}
                               for p, n in sorted(stay_positions.items(), key=lambda x: -x[1])],
            'one_step_alternatives': alternatives}

def main():
    torch.set_num_threads(1)
    config_class, env_class = audit.load_environment()
    config = config_class(**json.loads((audit.SOURCE.parent / 'task.json').read_text(encoding='utf-8')))
    last_clean = {4: 362, 6: 574, 9: 327}
    rows = [inspect(seed, step, config, env_class) for seed, step in last_clean.items()]
    out = audit.REPORT / 'reward_aliasing_audit.json'
    out.write_text(json.dumps(rows, indent=2), encoding='utf-8')
    for row in rows:
        print(row['seed'], 'step', row['step'], 'pos', row['position'],
              'dirt', row['residual_dirt'], 'same_obs_if_clean', row['same_observation_if_remote_dirt_removed'],
              'P(Stay)', round(row['action_probabilities']['Stay'], 3),
              'top_stay_pos', row['stay_positions'][:2],
              'stay_reward', row['one_step_alternatives'][6]['reward'])

if __name__ == '__main__':
    main()
