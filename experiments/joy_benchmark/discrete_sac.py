"""Categorical SAC with exact expectations over the seven actions."""

from copy import deepcopy

import numpy as np
import torch
from stable_baselines3.common.buffers import ReplayBuffer
from torch import nn
from torch.nn import functional as F


class DiscreteSAC:
    def __init__(self, env, seed, settings):
        self.env = env
        self.settings = settings
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        width, = env.observation_space.shape
        self.action_count = int(env.action_space.n)

        def network():
            return nn.Sequential(nn.Linear(width, 128), nn.Tanh(), nn.Linear(128, 128),
                                 nn.Tanh(), nn.Linear(128, self.action_count))

        self.actor = network()
        self.critics = nn.ModuleList([network(), network()])
        self.targets = deepcopy(self.critics).requires_grad_(False)
        self.log_alpha = nn.Parameter(torch.tensor(float(np.log(settings['initial_alpha'])), dtype=torch.float32))
        lr = settings['learning_rate']
        self.policy_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = torch.optim.Adam(self.critics.parameters(), lr=lr)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=lr)
        self.target_entropy = settings['target_entropy_ratio'] * np.log(self.action_count)
        self.replay = ReplayBuffer(settings['buffer_size'], env.observation_space,
                                   env.action_space, device='cpu', n_envs=env.num_envs,
                                   handle_timeout_termination=True)
        self.num_timesteps = 0
        self.updates = 0

    @torch.no_grad()
    def predict(self, observation, deterministic=True):
        logits = self.actor(torch.as_tensor(observation, dtype=torch.float32))
        actions = logits.argmax(-1) if deterministic else torch.distributions.Categorical(logits=logits).sample()
        return actions.numpy(), None

    def update(self):
        batch = self.replay.sample(self.settings['batch_size'])
        alpha = self.log_alpha.detach().exp()
        with torch.no_grad():
            next_logp = self.actor(batch.next_observations).log_softmax(-1)
            next_q = torch.minimum(*(target(batch.next_observations) for target in self.targets))
            soft_value = (next_logp.exp() * (next_q - alpha * next_logp)).sum(-1, keepdim=True)
            target_q = batch.rewards + self.settings['gamma'] * (1 - batch.dones) * soft_value

        critic_loss = sum(F.mse_loss(critic(batch.observations).gather(1, batch.actions.long()), target_q)
                          for critic in self.critics)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        logp = self.actor(batch.observations).log_softmax(-1)
        probabilities = logp.exp()
        with torch.no_grad():
            q = torch.minimum(*(critic(batch.observations) for critic in self.critics))
        actor_loss = (probabilities * (alpha * logp - q)).sum(-1).mean()
        self.policy_optimizer.zero_grad()
        actor_loss.backward()
        self.policy_optimizer.step()

        entropy = -(probabilities.detach() * logp.detach()).sum(-1).mean()
        self.alpha_optimizer.zero_grad()
        (self.log_alpha * (entropy - self.target_entropy)).backward()
        self.alpha_optimizer.step()

        with torch.no_grad():
            for target, current in zip(self.targets.parameters(), self.critics.parameters()):
                target.lerp_(current, self.settings['tau'])
        self.updates += 1

    def save_state(self, path):
        """Full training state (networks, optimizers, alpha, replay buffer, RNGs) so training can continue later."""
        torch.save({'actor': self.actor.state_dict(), 'critics': self.critics.state_dict(),
                    'targets': self.targets.state_dict(), 'log_alpha': self.log_alpha.detach().clone(),
                    'policy_optimizer': self.policy_optimizer.state_dict(),
                    'critic_optimizer': self.critic_optimizer.state_dict(),
                    'alpha_optimizer': self.alpha_optimizer.state_dict(), 'replay': self.replay,
                    'num_timesteps': self.num_timesteps, 'updates': self.updates,
                    'numpy_rng': self.rng.bit_generator.state, 'torch_rng': torch.get_rng_state()}, path)

    def load_state(self, path):
        state = torch.load(path, weights_only=False)
        self.actor.load_state_dict(state['actor'])
        self.critics.load_state_dict(state['critics'])
        self.targets.load_state_dict(state['targets'])
        with torch.no_grad():
            self.log_alpha.copy_(state['log_alpha'])
        self.policy_optimizer.load_state_dict(state['policy_optimizer'])
        self.critic_optimizer.load_state_dict(state['critic_optimizer'])
        self.alpha_optimizer.load_state_dict(state['alpha_optimizer'])
        self.replay = state['replay']
        self.num_timesteps = state['num_timesteps']
        self.updates = state['updates']
        self.rng.bit_generator.state = state['numpy_rng']
        torch.set_rng_state(state['torch_rng'])

    def learn(self, total_timesteps, logger, resumed=False):
        observations = self.env.reset()
        if not resumed:
            logger.evaluate(self)
        while self.num_timesteps < total_timesteps:
            if self.num_timesteps < self.settings['learning_starts']:
                actions = self.rng.integers(self.action_count, size=self.env.num_envs)
            else:
                actions, _ = self.predict(observations, deterministic=False)
            next_observations, rewards, dones, infos = self.env.step(actions)
            replay_next = next_observations.copy()
            for index in np.flatnonzero(dones):
                replay_next[index] = infos[index]['terminal_observation']
            self.replay.add(observations, replay_next, actions, rewards, dones, infos)
            observations = next_observations
            self.num_timesteps += self.env.num_envs
            logger.record_episodes(self.num_timesteps, infos)
            if self.num_timesteps >= self.settings['learning_starts']:
                self.update()
            logger.evaluate_if_due(self)
            logger.checkpoint_if_due(self)

    def save(self, path):
        torch.save({'actor': self.actor.state_dict(), 'critics': self.critics.state_dict(),
                    'targets': self.targets.state_dict(), 'log_alpha': self.log_alpha.detach(),
                    'settings': self.settings, 'num_timesteps': self.num_timesteps}, path)
