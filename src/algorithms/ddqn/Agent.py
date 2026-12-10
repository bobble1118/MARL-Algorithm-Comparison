import random

import numpy as np
import torch
import torch.optim as optim

from src.networks.Network import QNetwork
from src.utils.ExperiencesReplay import PrioritizedReplayBuffer


def to_tensor(x, dtype=torch.float32, device="cpu"):
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


class DDQNAgent:
    """獨立 DDQN + PER。CTN / Hysteretic 繼承本類別，只覆寫 choose_action / loss / priority / before_train。"""

    def __init__(self, state_size, actions, agent_index, learning_rate=0.0001, gamma=0.9, tau=0.01,
                 batch_size=64, buffer_capacity=100000, device="cuda", clip_value=1.0):
        self.agent_index = agent_index
        self.action_size = len(actions)
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.buffer_capacity = buffer_capacity
        self.device = device
        self.clip_value = clip_value

        self.replay_buffer = PrioritizedReplayBuffer(buffer_capacity)
        self.online_network = QNetwork(state_size, self.action_size).to(device)
        self.target_network = QNetwork(state_size, self.action_size).to(device)
        self.optimizer = optim.Adam(self.online_network.parameters(), lr=learning_rate)

    # ---- 可覆寫的部分 ----
    def choose_action(self, state, epsilon, *_):
        if random.random() < epsilon:
            return random.randrange(self.action_size)
        with torch.no_grad():
            return self.online_network(to_tensor([state], device=self.device)).argmax(dim=1).item()

    def priority(self, td):
        """新 transition 進 buffer 的 priority"""
        return abs(max(-10.0, min(10.0, td))) + 1e-5

    def loss(self, td, weight):
        return (weight * td.pow(2)).mean()

    def before_train(self, states, actions, fails):
        pass

    # ---- 共用流程 ----
    def soft_update(self):
        for t, s in zip(self.target_network.parameters(), self.online_network.parameters()):
            t.data.copy_(self.tau * s.data + (1.0 - self.tau) * t.data)

    def target_q(self, rewards, next_states, dones):
        """Double DQN target：online 選動作、target 估值"""
        next_action = self.online_network(next_states).argmax(dim=1, keepdim=True)
        next_q = self.target_network(next_states).gather(1, next_action).squeeze(1)
        return rewards + self.gamma * next_q * (1 - dones)

    def store_transition(self, state, action, reward, next_state, done, fail):
        with torch.no_grad():
            s = to_tensor([state], device=self.device)
            q = self.online_network(s)[0, action]
            target = self.target_q(to_tensor([reward], device=self.device),
                                   to_tensor([next_state], device=self.device),
                                   to_tensor([float(done)], device=self.device))[0]
        self.replay_buffer.push((state, action, reward, next_state, done, fail), self.priority((target - q).item()))

    def train(self):
        if len(self.replay_buffer) < self.buffer_capacity // 2:
            return 0.0

        batch, weight, indices = self.replay_buffer.sample(self.batch_size, return_indices=True)
        states, actions, rewards, next_states, dones, fails = zip(*batch)
        states = to_tensor(states, device=self.device)
        next_states = to_tensor(next_states, device=self.device)
        rewards = to_tensor(rewards, device=self.device)
        dones = to_tensor(dones, device=self.device)
        fails = to_tensor(fails, device=self.device)
        actions = to_tensor(actions, dtype=torch.int64, device=self.device).unsqueeze(1)
        weight = to_tensor(weight, device=self.device)

        self.before_train(states, actions.squeeze(1), fails)

        with torch.no_grad():
            target = self.target_q(rewards, next_states, dones)
        q = self.online_network(states).gather(1, actions).squeeze(1)
        loss = self.loss(target - q, weight)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online_network.parameters(), self.clip_value)
        self.optimizer.step()

        with torch.no_grad():
            new_q = self.online_network(states).gather(1, actions).squeeze(1)
        self.replay_buffer.update_priorities(indices, (target - new_q).abs().cpu().numpy() + 1e-5)
        self.soft_update()
        return loss.item()


class AgentsManager:
    agent_cls = DDQNAgent

    def __init__(self, num_agents, state_size, actions, **agent_kwargs):
        self.agents = [self.agent_cls(state_size, actions, i, **agent_kwargs) for i in range(num_agents)]
        self.device = self.agents[0].device

    def select_actions(self, joint_obs, epsilon, *extra):
        return [agent.choose_action(obs, epsilon, *extra) for agent, obs in zip(self.agents, joint_obs)]

    def store_transitions(self, states, actions, rewards, next_states, done, fail):
        for i, agent in enumerate(self.agents):
            agent.store_transition(states[i], actions[i], rewards[i], next_states[i], done, fail)

    def update(self):
        return [agent.train() for agent in self.agents]
