import torch
import torch.nn as nn
import torch.optim as optim
import random
import itertools
import numpy as np
from collections import defaultdict
from src.networks.Network import QNetwork
from src.utils.ExperiencesReplay import PrioritizedReplayBuffer
from src.algorithms.ddqn.Agent import to_tensor

# DDQN Agent
class DDQNAgent:
    def __init__(self, state_size, actions, agent_index, learning_rate=0.0001, gamma=0.9,
                tau=0.01, batch_size=64, device='cuda', clip_value=1.0):
        self.agent_index = agent_index
        self.action_size = len(actions)
        self.gamma = gamma
        self.tau = tau
        self.device = device
        self.clip_value = clip_value

        self.online_network = QNetwork(state_size, self.action_size).to(device)
        self.target_network = QNetwork(state_size, self.action_size).to(device)
        self.optimizer = optim.Adam(self.online_network.parameters(), lr=learning_rate)

    def soft_update(self, target, source):
        for t, s in zip(target.parameters(), source.parameters()):
            t.data.copy_(t.data * (1.0 - self.tau) + s.data * self.tau)

    def get_q_values(self, state):
        with torch.no_grad():
            return self.online_network(to_tensor([state], device=self.device)).cpu().numpy().flatten()

    def train(self, samples, weight, indices):
        i = self.agent_index
        states = to_tensor([s[i] for s, *_ in samples], device=self.device)
        actions = to_tensor([a[i] for _, a, *_ in samples], dtype=torch.int64, device=self.device)
        rewards = to_tensor([r[i] for _, _, r, *_ in samples], device=self.device)
        next_states = to_tensor([ns[i] for _, _, _, ns, *_ in samples], device=self.device)
        dones = to_tensor([d for *_, d, _ in samples], device=self.device)
        weight = to_tensor(weight, device=self.device)

        q_values = self.online_network(states)
        q_value = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q_values = self.online_network(next_states)
            next_actions = next_q_values.argmax(dim=1)
            next_q_target_values = self.target_network(next_states)
            next_q_value = next_q_target_values.gather(1, next_actions.unsqueeze(1)).squeeze(1)
            expected_q_value = rewards + self.gamma * next_q_value * (1 - dones)

        loss = nn.MSELoss(reduction='none')(q_value, expected_q_value)
        loss_mean = (loss * weight).mean()

        self.optimizer.zero_grad()
        loss_mean.backward()
        torch.nn.utils.clip_grad_norm_(self.online_network.parameters(), self.clip_value)
        self.optimizer.step()

        self.soft_update(self.target_network, self.online_network)

        with torch.no_grad():
            new_q_values = self.online_network(states)
            new_q_value = new_q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
            new_td_error = (expected_q_value - new_q_value).detach().cpu().numpy()

        return loss_mean.item(), new_td_error

class AgentsManager:
    def __init__(self, num_agents, state_size, actions, learning_rate=0.01, gamma=0.9,
                 tau=0.001, buffer_capacity=100000, batch_size=64, device='cuda', clip_value=1.0):
        self.agents = [DDQNAgent(agent_index=i, state_size=state_size, actions=actions, tau=tau,
                                  learning_rate=learning_rate, gamma=gamma, device=device, clip_value=clip_value)
                       for i in range(num_agents)]
        self.gamma = gamma
        self.num_agents = num_agents
        self.joint_actions = list(itertools.product(range(len(actions)), repeat=num_agents))
        self.buffer_capacity = buffer_capacity
        self.replay_buffer = PrioritizedReplayBuffer(buffer_capacity)
        self.batch_size = batch_size
        self.C_table = defaultdict(lambda: 1.0)   # 合作係數 C(s, a_joint)
        self.Nu_table = defaultdict(lambda: 0)    # 訪問次數
        self.device = device

    def store_transitions(self, state, action, reward, next_state, done, fail=False):
        td_error = self.TD_error(state, action, reward, next_state, done)
        transition = (state, action, reward, next_state, done, fail)
        self.replay_buffer.push(transition, td_error)

    @torch.no_grad()
    def TD_error(self, state, action, reward, next_state, done):
        """各 agent TD error 的總和（含正負號），作為 joint transition 的 priority"""
        total = 0.0
        for i, agent in enumerate(self.agents):
            s = to_tensor([state[i]], device=self.device)
            ns = to_tensor([next_state[i]], device=self.device)
            q = agent.online_network(s)[0, action[i]]
            next_a = agent.online_network(ns).argmax(dim=1, keepdim=True)
            next_q = agent.target_network(ns).gather(1, next_a)[0, 0]
            total += (reward[i] + self.gamma * next_q * (1 - float(done)) - q).item()
        return total

    def select_actions(self, joint_obs, epsilon=0.1):
        if random.random() < epsilon:
            return [random.choice(range(agent.action_size)) for agent in self.agents]

        best_score = -float('inf')
        best_joint_action = None

        for joint_action in self.joint_actions:
            key = (tuple(tuple(obs) for obs in joint_obs), tuple(joint_action))
            C = self.C_table[key]

            q_products = 1.0
            for i, agent in enumerate(self.agents):
                q_values = agent.get_q_values(joint_obs[i])
                q_ai = q_values[joint_action[i]]
                min_q = q_values.min()
                adjusted_q = max(C * q_ai - min_q, 1e-4)  # 防止乘積為 0
                q_products *= adjusted_q

            if q_products > best_score:
                best_score = q_products
                best_joint_action = joint_action

        return list(best_joint_action)

    def update(self):
        if len(self.replay_buffer) < (self.buffer_capacity // 2):
            return [0.0] * len(self.agents)

        batch, weight, indices = self.replay_buffer.sample(self.batch_size, return_indices=True)
        states, actions, _, _, _, fails = zip(*batch)

        all_losses = []
        all_td_errors = []

        for agent in self.agents:
            loss, td_errors = agent.train(batch, weight, indices)
            all_losses.append(loss)
            all_td_errors.append(td_errors)

        mean_td_error = np.mean(np.abs(all_td_errors), axis=0)
        self.replay_buffer.update_priorities(indices, mean_td_error)

        for i in range(len(batch)):
            state_i = states[i]
            action_i = actions[i]
            fail_i = fails[i]
            key = (tuple(tuple(s) for s in state_i), tuple(action_i))
            self.Nu_table[key] += 1
            nu = self.Nu_table[key]
            C = self.C_table[key]
            delta_C = -C / nu if fail_i else -(C - 1) / nu
            self.C_table[key] = np.clip(C + delta_C, 0, 2)

        return all_losses
    
   