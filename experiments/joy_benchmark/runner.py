"""Shared runner embedded in the five Kaggle notebooks by build_notebooks.py."""

import csv
from collections import deque
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import platform
import random
import shutil
import sys
import time
from types import ModuleType

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import sb3_contrib
import stable_baselines3
import torch
from sb3_contrib import TRPO
from stable_baselines3 import A2C, DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv


ALGORITHM_SETTINGS = {
    'TRPO': dict(n_steps=1024, batch_size=256, gae_lambda=.995, learning_rate=.001,
                 n_critic_updates=10, target_kl=.01, cg_max_steps=10, cg_damping=.1,
                 line_search_max_iter=10, line_search_shrinking_factor=.8, normalize_advantage=True),
    'DQN': dict(learning_rate=.0001, buffer_size=100_000, learning_starts=1000, batch_size=128,
                exploration_initial_eps=1., exploration_final_eps=.05, exploration_fraction=.1,
                tau=.005, target_update_interval=1000, train_freq=4, gradient_steps=1, max_grad_norm=10.),
    'A2C': dict(n_steps=256, learning_rate=.0003, gae_lambda=.995, ent_coef=.01, vf_coef=.5,
                normalize_advantage=True, max_grad_norm=.5, use_rms_prop=True),
    'SAC': dict(learning_rate=.0003, buffer_size=100_000, learning_starts=1000, batch_size=256,
                tau=.005, initial_alpha=.03, target_entropy_ratio=.7),
}


def profile_for(grid, stage, smoke, initial_battery=None):
    profile = deepcopy(PROFILES[f'{grid}:{stage}'])
    if initial_battery is not None:
        # Only the 14x14-50x50 environments support an initial-battery range override.
        if profile['environment'] not in ('static_large', 'dynamic_large'):
            raise ValueError('INITIAL_BATTERY hanya untuk grid 14x14 sampai 50x50.')
        low, high = (float(value) for value in initial_battery)
        if not 0 <= low <= high <= profile['task']['capacity']:
            raise ValueError('INITIAL_BATTERY harus (rendah, tinggi) dengan 0 <= rendah <= tinggi <= kapasitas.')
        profile['task']['initial_battery'] = [low, high]
    if smoke:
        profile['task']['max_steps'] = 12
        profile.update(timesteps=2048, eval_interval=1024, checkpoint_interval=1024,
                       validation_episodes=1, final_episodes=2)
    return profile


def environment_module(source_key):
    name = 'joy_benchmark_' + source_key
    if name not in sys.modules:
        module = ModuleType(name)
        module.__dict__.update(gym=gym, spaces=spaces, np=np, torch=torch, dataclass=dataclass,
                               OBSTACLES_BY_GRID=OBSTACLES_BY_GRID)
        sys.modules[name] = module
        try:
            exec(compile(ENVIRONMENT_SOURCES[source_key], name, 'exec'), module.__dict__)
        except Exception:
            del sys.modules[name]
            raise
    return sys.modules[name]


class RewardScale(gym.RewardWrapper):
    def __init__(self, env, scale):
        super().__init__(env)
        self.scale = scale

    def reward(self, reward):
        return self.scale * reward


def algorithm_settings(algorithm, profile, smoke):
    settings = deepcopy(profile['ppo'] if algorithm == 'PPO' else ALGORITHM_SETTINGS[algorithm])
    settings['gamma'] = profile['ppo']['gamma']
    if smoke and 'n_steps' in settings:
        settings['n_steps'] = 32
    if smoke and 'learning_starts' in settings:
        settings['learning_starts'] = 64
    return settings


def create_model(algorithm, env, seed, settings):
    kwargs = settings.copy()
    if algorithm == 'SAC':
        return DiscreteSAC(env, seed, kwargs)
    if algorithm == 'PPO':
        kwargs.pop('final_ent_coef')
        start = kwargs['learning_rate']
        end = kwargs.pop('final_learning_rate')

        def linear_schedule(remaining):
            return start + min(1., max(0., 1. - remaining)) * (end - start)

        kwargs['learning_rate'] = linear_schedule
    network = [128, 128] if algorithm == 'DQN' else dict(pi=[128, 128], vf=[128, 128])
    model_class = {'PPO': PPO, 'TRPO': TRPO, 'A2C': A2C, 'DQN': DQN}[algorithm]
    return model_class('MlpPolicy', env, seed=seed, device='cpu', verbose=0,
                       policy_kwargs=dict(net_arch=network, activation_fn=torch.nn.Tanh), **kwargs)


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def encode_numpy(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'Cannot encode {type(value).__name__}')


class TrainingLog(BaseCallback):
    def __init__(self, output, evaluate, interval, budget, entropy, checkpoint_interval, extension, resume_dir=None,
                 stop_at=None):
        super().__init__()
        self.stop_at = stop_at
        self.output = output
        self.run_evaluation = evaluate
        self.interval = self.next_eval = interval
        self.budget = budget
        self.entropy = entropy
        self.checkpoint_interval = self.next_checkpoint = checkpoint_interval
        self.extension = extension
        self.checkpoints = []
        self.window = deque(maxlen=100)
        self.episode_count = 0
        self.history = []
        if resume_dir is None:
            self.file = (output / 'learning_curve.csv').open('w', newline='', encoding='utf-8')
            self.writer = csv.writer(self.file)
            self.writer.writerow(['timesteps', 'episode', 'env_index', 'total_reward', 'mean_reward'])
        else:
            # Continue a stopped run: copy the first part's logs and checkpoints, then append to them.
            resume_dir = Path(resume_dir)
            for source in [*resume_dir.glob('checkpoint_*'), resume_dir / 'checkpoints.json',
                           resume_dir / 'learning_curve.csv', resume_dir / 'policy_eval.csv']:
                shutil.copy2(source, output / source.name)
            self.checkpoints = json.loads((output / 'checkpoints.json').read_text(encoding='utf-8'))
            with (output / 'learning_curve.csv').open(newline='', encoding='utf-8') as handle:
                rows = list(csv.DictReader(handle))
            self.episode_count = len(rows)
            self.window.extend(float(row['total_reward']) for row in rows[-100:])
            with (output / 'policy_eval.csv').open(newline='', encoding='utf-8') as handle:
                self.history = [{key: (float(value) if value not in ('', 'None') else None) for key, value in row.items()}
                                for row in csv.DictReader(handle)]
            reached = self.history[-1]['timesteps']
            self.next_eval = (int(reached) // interval + 1) * interval
            self.next_checkpoint = (int(reached) // checkpoint_interval + 1) * checkpoint_interval
            self.file = (output / 'learning_curve.csv').open('a', newline='', encoding='utf-8')
            self.writer = csv.writer(self.file)

    def evaluate(self, model):
        metrics, _ = self.run_evaluation(model)
        self.history.append({
            'timesteps': model.num_timesteps,
            'remaining_dirt': metrics['mean_final_dirt'],
            'depletions': metrics['mean_depletions'],
            'total_reward': metrics['mean_reward'],
            'success_rate': metrics['success_rate'],
            'mean_normalized_dirt': metrics.get('mean_normalized_dirt'),
            'mean_near_clean_cell_fraction': metrics.get('mean_near_clean_cell_fraction'),
        })
        write_csv(self.output / 'policy_eval.csv', self.history)
        print(f"{model.num_timesteps:,} timesteps | dirt={metrics['mean_final_dirt']:.3f} | "
              f"depletion={metrics['mean_depletions']:.3f}", flush=True)

    def evaluate_if_due(self, model):
        if model.num_timesteps >= self.next_eval:
            self.evaluate(model)
            self.next_eval = (model.num_timesteps // self.interval + 1) * self.interval

    def save_checkpoint(self, model, milestone):
        label = f'{milestone // 1_000_000}m' if milestone % 1_000_000 == 0 else str(milestone)
        name = f'checkpoint_{label}{self.extension}'
        model.save(self.output / name)
        self.checkpoints.append(dict(file=name, milestone=milestone, timesteps=model.num_timesteps))
        (self.output / 'checkpoints.json').write_text(json.dumps(self.checkpoints, indent=2), encoding='utf-8')

    def checkpoint_if_due(self, model):
        while model.num_timesteps >= self.next_checkpoint and self.next_checkpoint <= self.budget:
            self.save_checkpoint(model, self.next_checkpoint)
            self.next_checkpoint += self.checkpoint_interval

    def _on_training_start(self):
        self.evaluate(self.model)

    def _on_rollout_start(self):
        self.evaluate_if_due(self.model)
        self.checkpoint_if_due(self.model)

    def _on_rollout_end(self):
        if self.entropy is not None:
            start, end = self.entropy
            self.model.ent_coef = start + min(1., self.num_timesteps / self.budget) * (end - start)

    def record_episodes(self, step, infos):
        for index, info in enumerate(infos):
            if 'episode' in info:
                reward = float(info['episode']['r'])
                self.window.append(reward)
                self.episode_count += 1
                self.writer.writerow([step, self.episode_count, index, reward, np.mean(self.window)])
        self.file.flush()

    def _on_step(self):
        self.record_episodes(self.num_timesteps, self.locals['infos'])
        # STOP_AT ends PPO/TRPO early; schedules still follow the full budget.
        return self.stop_at is None or self.num_timesteps < self.stop_at


def train_seed(algorithm, grid, stage, seed, profile, output, smoke, stop_at=None, resume_dir=None):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source_key = profile['environment']
    environment = environment_module(source_key)
    config = environment.TaskConfig(**profile['task'])
    source = ENVIRONMENT_SOURCES[source_key]
    source_header = ('from dataclasses import dataclass\nimport gymnasium as gym\n'
                     'from gymnasium import spaces\nimport numpy as np\nimport torch\n\n')
    snapshot = (source_header + source.replace('OBSTACLES_BY_GRID', repr(OBSTACLES_BY_GRID))).encode('utf-8')
    settings = algorithm_settings(algorithm, profile, smoke)
    manifest = dict(algorithm=algorithm, task='continuing_cleanliness', grid=grid, stage=stage,
                    device='cpu', torch_threads=1,
                    environment_class='StandaloneCleaningRobotEnv', training_seed=seed,
                    arguments=dict(seed=seed, timesteps=profile['timesteps']),
                    config=profile['task'], hyperparameters=settings, training_from_scratch=True,
                    environment_source=ENVIRONMENT_REFERENCES[source_key],
                    source_sha256=hashlib.sha256(snapshot).hexdigest(), benchmark_profile=profile,
                    smoke_test=smoke, selection='last_model', stop_at=stop_at,
                    resumed_from_directory=None if resume_dir is None else Path(resume_dir).name,
                    versions=dict(python=platform.python_version(), gymnasium=gym.__version__,
                                  numpy=np.__version__, torch=torch.__version__,
                                  stable_baselines3=stable_baselines3.__version__, sb3_contrib=sb3_contrib.__version__))
    output.mkdir(parents=True, exist_ok=False)
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    (output / 'source_snapshot.py').write_bytes(snapshot)

    def create_env():
        return RewardScale(Monitor(environment.StandaloneCleaningRobotEnv(config)), profile['reward_scale'])

    env = DummyVecEnv([create_env] * profile['n_envs'])
    env.seed(seed if resume_dir is None else seed + 1_000_003)  # a resumed run starts new episodes
    validation_seeds = [config.map_seed] if stage == 'static' else range(90_000, 90_000 + profile['validation_episodes'])
    final_seeds = [config.map_seed] if stage == 'static' else range(1_000_000, 1_000_000 + profile['final_episodes'])
    # The static dirt map is fixed by map_seed; the reset seed only draws the initial battery. With a random
    # initial battery, evaluate several draws (5 validation, 20 final) and also once with a full battery.
    random_start = stage == 'static' and config.initial_battery[0] != config.initial_battery[1]
    if random_start:
        validation_seeds = [config.map_seed + index for index in range(1 if smoke else 5)]
        final_seeds = [config.map_seed + index for index in range(2 if smoke else 20)]

    def validation(model):
        return environment.evaluate_model(model, config, validation_seeds)

    entropy = (settings['ent_coef'], settings['final_ent_coef']) if algorithm == 'PPO' else None
    extension = '.pt' if algorithm == 'SAC' else '.zip'
    log = TrainingLog(output, validation, profile['eval_interval'], profile['timesteps'], entropy,
                      profile['checkpoint_interval'], extension, resume_dir, stop_at)
    try:
        started = time.perf_counter()
        model = create_model(algorithm, env, seed, settings)
        if resume_dir is not None:
            if algorithm == 'SAC':
                model.load_state(Path(resume_dir) / 'resume_state.pt')
            else:
                # PPO/TRPO: weights and optimizer come from last_model.zip, the step count from results.json.
                model.set_parameters(Path(resume_dir) / 'last_model.zip', exact_match=True, device='cpu')
                previous = json.loads((Path(resume_dir) / 'results.json').read_text(encoding='utf-8'))
                model.num_timesteps = previous['actual_timesteps']
            print(f'Resumed from {model.num_timesteps:,} timesteps', flush=True)
        if algorithm == 'SAC':
            model.learn(stop_at or profile['timesteps'], log, resumed=resume_dir is not None)
        elif resume_dir is not None:
            # SB3 adds num_timesteps to total_timesteps here, so the schedules continue on the full budget.
            model.learn(total_timesteps=profile['timesteps'] - model.num_timesteps, callback=log,
                        reset_num_timesteps=False)
        else:
            model.learn(total_timesteps=profile['timesteps'], callback=log)
        log.checkpoint_if_due(model)
        log.evaluate(model)
        metrics, rows = environment.evaluate_model(model, config, final_seeds)
        write_csv(output / 'final_argmax_eval.csv', rows)
        full_battery = None
        if random_start:
            full_config = environment.TaskConfig(**{**profile['task'],
                                                    'initial_battery': [config.capacity, config.capacity]})
            full_battery, full_rows = environment.evaluate_model(model, full_config, [config.map_seed])
            write_csv(output / 'final_argmax_full_battery_eval.csv', full_rows)
        model.save(output / ('last_model.pt' if algorithm == 'SAC' else 'last_model.zip'))
        if algorithm == 'SAC' and stop_at is not None and stop_at < profile['timesteps']:
            model.save_state(output / 'resume_state.pt')  # input of the second part (RESUME_DIR)
        results = dict(actual_timesteps=model.num_timesteps, final_argmax=metrics,
                       completed_episodes=log.episode_count, training_seconds=time.perf_counter() - started)
        if full_battery is not None:
            results['final_argmax_full_battery'] = full_battery
        (output / 'results.json').write_text(
            json.dumps(results, indent=2, allow_nan=False, default=encode_numpy), encoding='utf-8')
        return results
    finally:
        log.file.close()
        env.close()


def run_selected(algorithm, grid, stage, seeds, workdir, tag, smoke=False, initial_battery=None, stop_at=None,
                 resume_dir=None):
    if not seeds or any(type(seed) is not int or seed < 0 for seed in seeds) or len(seeds) != len(set(seeds)):
        raise ValueError('SEEDS harus berisi bilangan bulat nonnegatif yang unik.')
    if not tag or any(char not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for char in tag):
        raise ValueError('RUN_TAG hanya boleh berisi huruf, angka, tanda hubung, atau garis bawah.')
    profile = profile_for(grid, stage, smoke, initial_battery)
    if resume_dir is not None and (algorithm not in ('SAC', 'PPO', 'TRPO') or len(seeds) != 1):
        raise ValueError('RESUME_DIR hanya untuk SAC, PPO, atau TRPO dengan satu seed.')
    if stop_at is not None and algorithm == 'SAC' and len(seeds) != 1:
        raise ValueError('STOP_AT untuk SAC hanya dengan satu seed.')
    if stop_at is not None and not 0 < stop_at < profile['timesteps']:
        raise ValueError('STOP_AT harus di antara 0 dan budget timestep.')
    root = Path(workdir) / 'joy_benchmark' / algorithm.lower() / f'{grid}x{grid}' / stage
    if smoke:
        tag += '_smoke'
    results = []
    for seed in seeds:
        output = root / tag / f'seed_{seed}'
        print(f'{algorithm} | {grid}x{grid} | {stage} | seed {seed} | {profile["provenance"]}', flush=True)
        results.append(train_seed(algorithm, grid, stage, seed, profile, output, smoke, stop_at, resume_dir))
    return root / tag, results
