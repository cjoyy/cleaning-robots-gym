"""Measure two vectorization backends on the same Kaggle CPU runner."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
from statistics import median
import time

import numpy as np
import stable_baselines3
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
import torch

import train


def make_env_class(config, dynamic):
    def make_env():
        env = Monitor(train.StandaloneCleaningRobotEnv(config))
        return train.TrainingRewardScale(env) if dynamic else train.ScaleTrainingReward(env, .01)

    return make_env


def vector_env(backend, factory):
    factories = [factory for _ in range(8)]
    if backend == 'subproc':
        return SubprocVecEnv(factories, start_method='forkserver')
    return DummyVecEnv(factories)


def verify_transitions(factory):
    rng = np.random.default_rng(2026)
    envs = [vector_env(backend, factory) for backend in ('dummy', 'subproc')]
    try:
        for env in envs:
            env.seed(2026)
        np.testing.assert_array_equal(envs[0].reset(), envs[1].reset())
        for actions in rng.integers(0, 7, size=(512, 8)):
            first, second = (env.step(actions) for env in envs)
            np.testing.assert_array_equal(first[0], second[0])
            # DummyVecEnv buffers rewards in float32. Compare at PPO buffer precision.
            np.testing.assert_array_equal(first[1].astype(np.float32), second[1].astype(np.float32))
            np.testing.assert_array_equal(first[2], second[2])
    finally:
        for env in envs:
            env.close()


class TimedPPO(PPO):
    def collect_rollouts(self, *args, **kwargs):
        start = time.perf_counter()
        result = super().collect_rollouts(*args, **kwargs)
        self.rollout_seconds += time.perf_counter() - start
        return result

    def train(self):
        start = time.perf_counter()
        super().train()
        self.update_seconds += time.perf_counter() - start


def run(factory, backend, seed, steps):
    start = time.perf_counter()
    env = vector_env(backend, factory)
    try:
        model = TimedPPO('MlpPolicy', env, n_steps=256, batch_size=256, n_epochs=4,
                         learning_rate=lambda remaining: 1e-6 + (1e-4 - 1e-6) * max(0., remaining),
                         gamma=.995, gae_lambda=.995, clip_range=.1, max_grad_norm=.5,
                         target_kl=.01, ent_coef=.003, seed=seed, device='cpu',
                         policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128]),
                                            activation_fn=torch.nn.Tanh, ortho_init=True))
        setup_seconds = time.perf_counter() - start
        model.rollout_seconds = model.update_seconds = 0.
        start = time.perf_counter()
        model.learn(steps)
        learn_seconds = time.perf_counter() - start
        digest = hashlib.sha256()
        for tensor in model.policy.state_dict().values():
            digest.update(tensor.detach().cpu().numpy().tobytes())
        return dict(backend=backend, seed=seed, setup_seconds=setup_seconds, steps=model.num_timesteps,
                    rollout_seconds=model.rollout_seconds, update_seconds=model.update_seconds,
                    learn_seconds=learn_seconds, steps_per_second=model.num_timesteps / learn_seconds,
                    policy_digest=digest.hexdigest())
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', type=Path, required=True)
    parser.add_argument('--stage', type=int, required=True, choices=[1, 2])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=32768)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    config = train.TaskConfig(**json.loads(args.task.read_text()))
    factory = make_env_class(config, args.stage == 2)
    verify_transitions(factory)
    evaluations = []
    for seed, order in [(0, ('dummy', 'subproc')), (1, ('subproc', 'dummy'))]:
        pair = [run(factory, backend, seed, args.steps) for backend in order]
        evaluations.extend(pair)
        for row in pair:
            print(json.dumps(row), flush=True)
    medians = {backend: median(r['steps_per_second'] for r in evaluations if r['backend'] == backend)
               for backend in ('dummy', 'subproc')}
    result = dict(grid=config.grid_size, stage=args.stage, cpu_count=os.cpu_count(),
                  cpu_affinity=len(os.sched_getaffinity(0)), platform=platform.platform(),
                  sb3=stable_baselines3.__version__, envs=8, rollout_steps_per_env=256,
                  transition_check_steps_per_env=512, median_steps_per_second=medians,
                  subproc_speed_ratio=medians['subproc'] / medians['dummy'],
                  identical_policy_each_seed=[
                      len({r['policy_digest'] for r in evaluations if r['seed'] == seed}) == 1
                      for seed in (0, 1)], runs=evaluations)
    args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
