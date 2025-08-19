import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import Network as Net
import ExperiencesReplay as Exp
import CTNetwork as ctn
import ADF

class DDQNAgent:
    def __init__(self, state_size, actions, agent_index, learning_rate=0.0001, gamma=0.9,
                 tau = 0.01, batch_size=64, buffer_capacity = 100000,
                 device='cuda', ADF_weight=0.5, lambda_h=0.9, lambda_l=0.1, clip_value=1.0):
        self.agent_index = agent_index
        self.state_size = state_size
        self.actions = actions
        self.action_size = len(actions)

        self.learning_rate = learning_rate
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.device = device
        self.clip_value = clip_value

        self.ADF_weight = ADF_weight

        self.buffer_capacity = buffer_capacity
        self.replay_buffer = Exp.PrioritizedReplayBuffer(buffer_capacity)
        self.batch_size = batch_size

        self.online_network = Net.QNetwork(self.state_size, self.action_size).to(self.device)
        self.target_network = Net.QNetwork(self.state_size, self.action_size).to(self.device)
        self.optimizer = optim.Adam(self.online_network.parameters(), lr=self.learning_rate)

        self.ctn_net = ctn.CTN(self.state_size, self.action_size, device=device, lambda_h=lambda_h, lambda_l=lambda_l).to(self.device)
        self.cold_start = False

    def update_target_network(self):
        self.target_network.load_state_dict(self.online_network.state_dict())

    def soft_update(self, tau=0.01):
        for target_param, param in zip(self.target_network.parameters(), self.online_network.parameters()):
            target_param.data.copy_(tau * param.data + (1.0 - tau) * target_param.data)

    def choose_action(self, state, epsilon, T_total, episode):
        if random.random() < epsilon:
            return random.choice(range(self.action_size))
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.online_network(state_tensor)
            c_values = self.ctn_net.evaluate_C(state_tensor).view(-1, self.action_size)
            adf_values = ADF.action_decision_fun(q_values, c_values, self.ADF_weight)
            self.ADF_weight = ADF.ADFweightADjust(T_total, episode)
        return adf_values.argmax(dim=1).item()

    def store_transition(self, state, action, reward, next_state, done, fail):
        td_error = self.TD_error(state, action, reward, next_state, done)
        transition = (state, action, reward, next_state, done, fail)
        self.replay_buffer.push(transition, td_error)

    def TD_error(self, state, action, reward, next_state, done):
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        next_state = torch.FloatTensor(next_state).unsqueeze(0).to(self.device)
        action = torch.tensor([action], dtype=torch.int64, device=self.device)
        reward = torch.tensor([reward], dtype=torch.float32, device=self.device)
        done = torch.tensor([done], dtype=torch.float32, device=self.device)

        q_value = self.online_network(state).gather(1, action.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_action = self.online_network(next_state).argmax(dim=1)
            next_q_value = self.target_network(next_state).gather(1, next_action.unsqueeze(1)).squeeze(1)
            expected_q = reward + self.gamma * next_q_value * (1 - done)
            td_error = np.abs((expected_q - q_value).clamp(-10.0, 10.0).item()) + 1e-5

        return td_error 

    def train(self):
        if len(self.replay_buffer) < self.buffer_capacity // 2:
            return 0.0

        # 使用 zip(*batch) 將 batch 的 tuple 拆成多個 list
        batch, weight, indices = self.replay_buffer.sample(self.batch_size, return_indices=True)
        states, actions, rewards, next_states, dones, fails = zip(*batch)

        # 轉換為 numpy array 再轉成 tensor，加速並避免 PyTorch 警告
        states      = torch.from_numpy(np.array(states, dtype=np.float32)).to(self.device)
        next_states = torch.from_numpy(np.array(next_states, dtype=np.float32)).to(self.device)
        rewards     = torch.from_numpy(np.array(rewards, dtype=np.float32)).to(self.device)
        dones       = torch.from_numpy(np.array(dones, dtype=np.float32)).to(self.device)
        fails       = torch.from_numpy(np.array(fails, dtype=np.float32)).to(self.device)
        actions     = torch.tensor(actions, dtype=torch.int64, device=self.device)
        weight      = torch.tensor(weight, dtype=torch.float32, device=self.device)

        self.ctn_net.train_step(states, actions, fails)

        q_values = self.online_network(states)
        q_value = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_action = self.online_network(next_states).argmax(dim=1)
            next_q = self.target_network(next_states).gather(1, next_action.unsqueeze(1)).squeeze(1)
            expected_q = rewards + self.gamma * next_q * (1 - dones)

        loss = nn.MSELoss(reduction='none' )(q_value, expected_q)
        loss_mean = (loss * weight).mean()

        self.optimizer.zero_grad()
        loss_mean.backward()
        torch.nn.utils.clip_grad_norm_(self.online_network.parameters(), self.clip_value)
        self.optimizer.step()

        with torch.no_grad():
            new_q = self.online_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
            new_td_error = np.abs((expected_q - new_q).detach().cpu().numpy()) + 1e-5
        
        self.replay_buffer.update_priorities(indices, new_td_error)
        self.soft_update()
        return loss_mean.item()

class AgentsManager:
    def __init__(self, num_agents, state_size, actions, learning_rate=0.01, gamma=0.9, tau=0.01, ADF_weight=0.5,
                 buffer_capacity=100000, batch_size=64, device='cuda', lambda_h=0.9, lambda_l=0.1, clip_value=1.0):
        self.num_agents = num_agents
        self.agents = [DDQNAgent(state_size, actions, i, learning_rate, gamma, tau=tau
                                    ,ADF_weight=ADF_weight, batch_size=batch_size, device=device, lambda_h=lambda_h,
                                    lambda_l=lambda_l, clip_value=clip_value, buffer_capacity=buffer_capacity)
                       for i in range(num_agents)]
        self.device = device
        self.gamma = gamma

    def select_actions(self, joint_obs, epsilon, T_total, episode):
        return [agent.choose_action(joint_obs[i], epsilon, T_total, episode) for i, agent in enumerate(self.agents)]
    
    def store_transitions(self, state_list, action_list, reward_list, next_state_list, done_flag, fail):
        for i, agent in enumerate(self.agents):
            agent.store_transition(state_list[i], action_list[i], reward_list[i], next_state_list[i], done_flag, fail)

    def update(self):
        losses = []

        for i, agent in enumerate(self.agents):
            loss = agent.train()
            losses.append(loss)
    
        return losses
