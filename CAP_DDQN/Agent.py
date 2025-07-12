import torch
import torch.nn as nn
import torch.optim as optim
import random
import itertools
import numpy as np
import Network as Net
import ExperiencesReplay as Exp
from collections import defaultdict

# DDQN Agent
class DDQNAgent:
    def __init__(self, state_size, actions, agent_index, learning_rate=0.01, gamma=0.9, epsilon_decay=0.995,
                tau=0.001, batch_size=64, device='cuda', clip_value=1.0):
        self.agent_index = agent_index
        self.state_size = state_size
        self.actions = actions
        self.action_size = len(actions)

        # Hyperparameters
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.device = device
        self.clip_value = clip_value

        # Build networks
        self.online_network = Net.QNetwork(self.state_size, self.action_size).to(self.device)
        self.target_network = Net.QNetwork(self.state_size, self.action_size).to(self.device)
        self.optimizer = optim.Adam(self.online_network.parameters(), lr=self.learning_rate)

    def soft_update(self, target, source):
        for t, s in zip(target.parameters(), source.parameters()):
            t.data.copy_(t.data * (1.0 - self.tau) + s.data * self.tau)

    def choose_action(self, epsilon, joint_observation=None, joint_action_space=None, C_table=None):
        if random.random() < epsilon:
            return random.choice(range(self.action_size))

        if joint_observation is not None and joint_action_space is not None:
            best_score = -float('inf')
            best_action = None
            for joint_action in joint_action_space:
                key = (tuple(tuple(obs) for obs in joint_observation), tuple(joint_action))
                C = C_table[key]
                state_tensor = torch.FloatTensor(joint_observation[self.agent_index]).unsqueeze(0).to(self.device)
                Q_values = self.online_network(state_tensor).detach().cpu().numpy().flatten()
                adjusted_Q = Q_values[joint_action[self.agent_index]] * C
                min_Q = Q_values.min()
                nash_score = max(adjusted_Q - min_Q, 0.0001)

                if nash_score > best_score:
                    best_score = nash_score
                    best_action = joint_action[self.agent_index]

            return best_action
        else:
            raise ValueError("Missing joint_observation or joint_action_space for CAP decision.")

    def train(self, samples, weight, indices):
        # 針對當前 agent 從 sample 中提取自己的部份
        state_batch = [s[self.agent_index] for s, _, _, _, _, _ in samples]
        action_batch = [a[self.agent_index] for _, a, _, _, _, _ in samples]
        reward_batch = [r[self.agent_index] for _, _, r, _, _, _ in samples]
        next_state_batch = [ns[self.agent_index] for _, _, _, ns, _, _ in samples]
        done_batch = [d for _, _, _, _, d, _ in samples]  # done 是全域的

        # 轉成 tensor
        states = torch.FloatTensor(state_batch).to(self.device)              # [batch, state_dim]
        actions = torch.tensor(action_batch, dtype=torch.int64, device=self.device)  # [batch]
        rewards = torch.FloatTensor(reward_batch).to(self.device)            # [batch]
        next_states = torch.FloatTensor(next_state_batch).to(self.device)    # [batch, state_dim]
        dones = torch.FloatTensor(done_batch).to(self.device)                # [batch]
        weight = torch.FloatTensor(weight).to(self.device)                   # [batch]

        # Q(s, a)
        q_values = self.online_network(states)
        q_value = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)  # [batch]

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

        # soft update
        self.soft_update(self.target_network, self.online_network)

        with torch.no_grad():
            new_q_values = self.online_network(states)
            new_q_value = new_q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
            new_td_error = (expected_q_value - new_q_value).detach().cpu().numpy()

        return loss_mean.item(), new_td_error

class DDQNAgentsManager:
    def __init__(self, num_agents, state_size, actions, learning_rate=0.01, gamma=0.9,
                 tau=0.001, buffer_capacity=100000, batch_size=64, device='cuda', clip_value=1.0):
        self.agents = [DDQNAgent(agent_index=i, state_size=state_size, actions=actions, tau=tau,
                                  learning_rate=learning_rate, gamma=gamma, device=device, clip_value=clip_value)
                       for i in range(num_agents)]
        self.gamma = gamma
        self.num_agents = num_agents
        self.joint_actions = list(itertools.product(range(len(actions)), repeat=num_agents))
        self.buffer_capacity = buffer_capacity
        self.replay_buffer = Exp.PrioritizedReplayBuffer(buffer_capacity)
        self.batch_size = batch_size
        self.C_table = defaultdict(lambda: 1.0)
        self.Nu_table = defaultdict(lambda: 0)
        self.device = device
        self.clip_value = clip_value

    def store_transition(self, state, action, reward, next_state, done, fail=False):
        td_error = self.TD_error(state, action, reward, next_state, done)
        transition = (state, action, reward, next_state, done, fail)
        self.replay_buffer.push(transition, td_error)

    def TD_error(self, state, action, reward, next_state, done):
        total_td_error = 0
        for index in range(self.num_agents):
            agent = self.agents[index]
            state_i = torch.FloatTensor(state[index]).unsqueeze(0).to(self.device)
            next_state_i = torch.FloatTensor(next_state[index]).unsqueeze(0).to(self.device)
            action_i = torch.tensor([action[index]], dtype=torch.int64, device=self.device)
            reward_i = torch.tensor([reward[index]], dtype=torch.float32, device=self.device)
            done_i = torch.tensor([done], dtype=torch.float32, device=self.device)

            q_values = agent.online_network(state_i)
            q_value = q_values.gather(1, action_i.unsqueeze(1)).squeeze(1)

            with torch.no_grad():
                next_q_values = agent.online_network(next_state_i)
                next_actions = next_q_values.argmax(dim=1)
                next_q_target_values = agent.target_network(next_state_i)
                next_q_value = next_q_target_values.gather(1, next_actions.unsqueeze(1)).squeeze(1)
                expected_q_value = reward_i + self.gamma * next_q_value * (1 - done_i)

            total_td_error += expected_q_value - q_value

        return total_td_error.item()

    def select_actions(self, joint_obs, epsilon=0.1):
        return [agent.choose_action(epsilon, joint_obs, self.joint_actions, self.C_table) for agent in self.agents]

    def update(self):
        if len(self.replay_buffer) < (self.buffer_capacity // 20):
            return [0.0] * len(self.agents)

        batch, weight, indices = self.replay_buffer.sample(self.batch_size, return_indices=True)
        states, actions, _, _, _, fails = zip(*batch)

        all_losses = []
        all_td_errors = []

        for agent in self.agents:
            loss, td_errors = agent.train(batch, weight, indices)
            all_losses.append(loss)
            all_td_errors.append(td_errors)

        # 平均 TD error 更新 priority
        mean_td_error = np.mean(np.abs(all_td_errors), axis=0)
        self.replay_buffer.update_priorities(indices, mean_td_error)

        # 更新 C_table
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
