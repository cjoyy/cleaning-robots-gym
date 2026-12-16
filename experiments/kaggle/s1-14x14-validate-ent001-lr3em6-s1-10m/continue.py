"""Run a matched PPO continuation with an optional ranking loss."""

import argparse
import hashlib
import inspect
import json
from pathlib import Path
import textwrap

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.ppo import ppo
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from train import ScaleTrainingReward, StandaloneCleaningRobotEnv, TaskConfig, evaluate_model


def ranking_ppo():
    source = textwrap.dedent(inspect.getsource(PPO.train))
    line = 'loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss'
    if source.count(line) != 1:
        raise RuntimeError('Unexpected PPO loss implementation')
    source = source.replace(line, line + '\n            loss = loss + self.ranking_loss()')
    namespace = vars(ppo).copy()
    exec(compile(source, '<PPO.train with ranking loss>', 'exec'), namespace)

    class RankingPPO(PPO):
        train = namespace['train']

        def set_parameters(self, load_path_or_dict, exact_match=True, device='auto'):
            # Reinitialize Adam for both arms, including parents with split optimizer groups.
            if isinstance(load_path_or_dict, dict) and 'policy.optimizer' in load_path_or_dict:
                load_path_or_dict = {key: value for key, value in load_path_or_dict.items()
                                     if key != 'policy.optimizer'}
                if set(load_path_or_dict) != {'policy'}:
                    raise ValueError('Unexpected parameter payload')
                exact_match = False
            return super().set_parameters(load_path_or_dict, exact_match, device)

        def ranking_loss(self):
            if not self.rank_coef:
                return 0.
            indices = self.anchor_rng.integers(0, len(self.anchor_actions), size=64)
            logits = self.policy.get_distribution(self.anchor_obs[indices]).distribution.logits
            actions = self.anchor_actions[indices]
            preferred = logits.gather(1, actions[:, None]).squeeze(1)
            competing = logits.masked_fill(
                torch.nn.functional.one_hot(actions, logits.size(1)).bool(),
                -torch.inf).max(dim=1).values
            loss = self.rank_coef * (0.1 + competing - preferred).clamp_min(0).mean()
            if self.branch_coef:
                logits = self.policy.get_distribution(self.branch_obs).distribution.logits
                preferred = logits[:, 2]
                rivals = logits[:, [0, 1, 3, 4, 5, 6]].max(dim=1).values
                loss = loss + self.branch_coef * (0.1 + rivals - preferred).clamp_min(0).mean()
            if self.prefix_coef:
                logits = self.policy.get_distribution(self.prefix_obs).distribution.logits
                preferred = logits.gather(1, self.prefix_actions[:, None]).squeeze(1)
                rivals = logits.masked_fill(
                    torch.nn.functional.one_hot(self.prefix_actions, logits.size(1)).bool(),
                    -torch.inf).max(dim=1).values
                violations = (0.03 + rivals - preferred).clamp_min(0)
                loss = loss + self.prefix_coef * violations.topk(16).values.mean()
            return loss

        def _excluded_save_params(self):
            return super()._excluded_save_params() + [
                'anchor_obs', 'anchor_actions', 'anchor_rng', 'branch_obs',
                'prefix_obs', 'prefix_actions']

    return RankingPPO


def reference(model, config, seed):
    env = StandaloneCleaningRobotEnv(config)
    obs, _ = env.reset(seed=config.map_seed)
    examples = []
    for step in range(1, config.max_steps + 1):
        action = int(model.predict(obs, deterministic=True)[0])
        if seed == 9 and env.dirt.data.sum() > 0:
            examples.append((obs.copy(), action))
        if seed == 6 and step >= 260:
            assert env.pos == (1, 264 - step) and step <= 262, (step, env.pos)
            action = 3
            examples.append((obs.copy(), action))
        obs, _, _, _, info = env.step(action)
        if seed == 6 and env.pos == env.dock and step >= 260:
            examples.append((obs.copy(), 5))
            break
    env.close()
    if seed == 9:
        assert info['total_dirt'] == env.depletions == 0, 'Reference rollout must succeed'
    else:
        assert len(examples) == 4 and env.depletions == 0
    return examples


def coverage_reference(model, config):
    env = StandaloneCleaningRobotEnv(config)
    obs, _ = env.reset(seed=config.map_seed)
    trace = []
    dock = None
    branch = []
    for step in range(1, config.max_steps + 1):
        action = int(model.predict(obs, deterministic=True)[0])
        trace.append((obs.copy(), action))
        if dock is None and env.pos == env.dock and env.battery < 3 and action == 5:
            dock = trace[-4:]
        if step == 342:
            assert env.pos == (9, 1) and abs(env.battery - 27.25) < 1e-8, (env.pos, env.battery)
            for _ in range(2):
                branch.append(env._obs().copy())
                env.step(2)
            break
        obs, _, _, _, _ = env.step(action)
    assert dock is not None and [action for _, action in dock] == [3, 3, 3, 5]
    while env.steps < config.max_steps:
        action = int(model.predict(env._obs(), deterministic=True)[0])
        env.step(action)
    assert env.dirt.data.sum() == 0 and env.depletions == 0
    env.close()
    return dock, np.stack(branch), trace[:-1]


def low_battery_reference(model, config):
    env = StandaloneCleaningRobotEnv(config)
    obs, _ = env.reset(seed=config.map_seed)
    for _ in range(257):
        action = int(model.predict(obs, deterministic=True)[0])
        obs, _, _, _, _ = env.step(action)
    assert env.pos == (1, 3) and abs(env.battery - 1.) < 1e-8
    examples = []
    for action in [3, 3] + [5] * 10:
        if len(examples) < 3:
            examples.append((obs.copy(), action))
        obs, _, _, _, _ = env.step(action)
    while env.steps < config.max_steps:
        action = int(model.predict(obs, deterministic=True)[0])
        obs, _, _, _, _ = env.step(action)
    assert env.dirt.data.sum() == 0 and env.depletions == 0
    env.close()
    return examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--rank-coef', type=float, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=131072)
    parser.add_argument('--coverage', action='store_true')
    parser.add_argument('--branch-coef', type=float, default=0.)
    parser.add_argument('--prefix-coef', type=float, default=0.)
    parser.add_argument('--learning-rate', type=float, default=1e-5)
    parser.add_argument('--entropy', type=float, default=.003)
    parser.add_argument('--eval-every', type=int, default=32768)
    parser.add_argument('--checkpoint-every', type=int, default=0)
    parser.add_argument('--expected', type=float, nargs=2)
    parser.add_argument('--resume-adam', action='store_true')
    parser.add_argument('--low-battery', action='store_true')
    args = parser.parse_args()
    if args.seed not in (6, 9) and (args.rank_coef or args.expected is None):
        parser.error('other seeds require plain PPO and an explicit initial outcome')
    if args.resume_adam and args.rank_coef:
        parser.error('resume-adam is only supported with plain PPO')
    if args.low_battery and (args.seed != 6 or args.coverage):
        parser.error('low-battery requires seed 6 without coverage mode')
    if args.coverage and (args.seed != 6 or not args.rank_coef):
        parser.error('coverage requires seed 6 with dock ranking active')
    if args.prefix_coef and not (args.coverage and args.branch_coef):
        parser.error('prefix ranking requires coverage and branch ranking')
    torch.set_num_threads(1)
    config = TaskConfig(**json.loads(args.config.read_text()))
    env = DummyVecEnv([lambda: ScaleTrainingReward(
        Monitor(StandaloneCleaningRobotEnv(config)), .01) for _ in range(8)])
    algorithm = PPO if args.resume_adam else ranking_ppo()
    model = algorithm.load(args.parent, env=env, device='cpu',
                           custom_objects={'learning_rate': args.learning_rate, 'ent_coef': args.entropy})
    model.set_random_seed(args.seed)
    history = []
    args.output.mkdir(parents=True, exist_ok=True)

    def evaluate(step):
        metrics, _ = evaluate_model(model, config, [config.map_seed])
        row = dict(step=step, dirt=metrics['mean_final_dirt'],
                   depletions=metrics['mean_depletions'], reward=metrics['mean_reward'])
        history.append(row)
        (args.output / 'progress.json').write_text(json.dumps(history, indent=2))
        print(row, flush=True)

    evaluate(0)
    initial = history[0]
    expected = tuple(args.expected) if args.expected is not None else (
        (0, 0) if args.seed == 9 else (2, 0) if args.coverage else (2, 1))
    assert (initial['dirt'], initial['depletions']) == expected
    if args.coverage:
        anchors, branch, prefix = coverage_reference(model, config)
        model.branch_obs = torch.as_tensor(branch)
        model.prefix_obs = torch.as_tensor(np.stack([obs for obs, _ in prefix]))
        model.prefix_actions = torch.as_tensor([action for _, action in prefix])
    elif args.low_battery:
        anchors = low_battery_reference(model, config)
    elif args.rank_coef:
        anchors = reference(model, config, args.seed)
    else:
        anchors = []
    model.rank_coef = args.rank_coef
    model.branch_coef = args.branch_coef
    model.prefix_coef = args.prefix_coef
    if args.rank_coef:
        model.anchor_obs = torch.as_tensor(np.stack([x[0] for x in anchors]))
        model.anchor_actions = torch.as_tensor([x[1] for x in anchors])
        model.anchor_rng = np.random.default_rng(args.seed)

    class Progress(BaseCallback):
        next_eval = args.eval_every
        next_checkpoint = args.checkpoint_every

        def _on_rollout_start(self):
            if self.num_timesteps >= self.next_eval:
                evaluate(self.num_timesteps)
                self.next_eval += args.eval_every
            if self.next_checkpoint and self.num_timesteps >= self.next_checkpoint:
                model.save(args.output / f'checkpoint_{self.num_timesteps:09d}')
                self.next_checkpoint += args.checkpoint_every

        def _on_step(self):
            return True

    model.learn(args.steps, callback=Progress())
    evaluate(model.num_timesteps)
    args.output.mkdir(parents=True, exist_ok=True)
    model.save(args.output / 'last_model')
    (args.output / 'results.json').write_text(json.dumps(dict(
        seed=args.seed, gamma=model.gamma, gae_lambda=model.gae_lambda,
        parent_sha256=hashlib.sha256(args.parent.read_bytes()).hexdigest(),
        rank_coef=args.rank_coef, branch_coef=args.branch_coef, prefix_coef=args.prefix_coef,
        prefix_count=len(prefix) if args.coverage else 0, coverage=args.coverage,
        low_battery=args.low_battery,
        learning_rate=args.learning_rate, entropy=args.entropy,
        optimizer='restored Adam' if args.resume_adam else 'fresh Adam',
        anchor_count=len(anchors), history=history, final=history[-1]), indent=2))
    env.close()


if __name__ == '__main__':
    main()
