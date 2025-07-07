import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
import Network as Net
import ExperiencesReplay as Exp
import CTNetwork as ctn
import ADF

# DDQN Agent
class DDQNAgent:
    def __init__(self, state, actions, learning_rate=0.01, gamma=0.9, epsilon_decay= 0.995,
                update_target_every = 10, buffer_capacity=100000, batch_size=64, device='cuda',
                ADF_weight=0.5, lambda_h=0.9, lambda_l=0.1, clip_value = 1.0):
        
        # Agent Information
        self.state = np.array(state)
        self.actions = actions
        self.state_size = self.state.shape[0]
        self.action_size = len(actions)

        # Hyperparameters   
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.batch_size = batch_size
        self.device = device
        self.clip_value = clip_value

        # Experience Replay
        self.buffer_capacity = buffer_capacity
        self.replay_buffer = Exp.PrioritizedReplayBuffer(buffer_capacity)
        
        # Build Online Network and Target Network
        self.online_network = Net.QNetwork(self.state_size, self.action_size).to(self.device)
        self.target_network = Net.QNetwork(self.state_size, self.action_size).to(self.device)
        self.optimizer = optim.Adam(self.online_network.parameters(), lr=self.learning_rate)

        # Build Cooperative Tendency Network
        self.ctn_net = ctn.CTN(self.state_size, self.action_size, device='cuda',
                                lambda_h=lambda_h, lambda_l=lambda_l).to(self.device)
        self.coldstart = False
        self.update_target_network()
        
        # Epsilon 用於 epsilon-greedy 探索策略
        self.epsilon = 1.0
        self.epsilon_min = 0.0001
        self.epsilon_decay = epsilon_decay

        # ADF 用於在 CTN 和 DDQN 之間權衡
        self.ADF_weight = ADF_weight
        
        self.update_target_every = update_target_every  

    def update_target_network(self):
        self.target_network.load_state_dict(self.online_network.state_dict())

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.choice(self.actions)
        else:
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)  # shape: [1, state_size]
            with torch.no_grad():
                q_values = self.online_network(state_tensor)
                c_values = self.ctn_net.evaluate_C(state_tensor).view(-1, self.action_size)
                adf_values = ADF.action_decision_fun(q_values, c_values, self.ADF_weight)
            return adf_values.argmax(dim=1).item()
        
    def store_transition(self, state, action, reward, next_state, done, fail = False):
        td_error = self.TD_error(state, action, reward, next_state, done)
        transition = (state, action, reward, next_state, done, fail)
        self.replay_buffer.push(transition, td_error)

    def TD_error(self, state, action, reward, next_state, done):
        # 將輸入轉成 tensor
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)  # shape [1, state_dim]
        next_state = torch.FloatTensor(next_state).unsqueeze(0).to(self.device)
        action = torch.tensor([action], dtype=torch.int64, device=self.device)  # shape [1]
        reward = torch.tensor([reward], dtype=torch.float32, device=self.device)
        done = torch.tensor([done], dtype=torch.float32, device=self.device)

        # Q(s, a)
        q_values = self.online_network(state)
        q_value = q_values.gather(1, action.unsqueeze(1)).squeeze(1)  # shape [1]

        # Q(s', a')
        with torch.no_grad():
            next_q_values = self.online_network(next_state)
            next_actions = next_q_values.argmax(dim=1)
            next_q_target_values = self.target_network(next_state)
            next_q_value = next_q_target_values.gather(1, next_actions.unsqueeze(1)).squeeze(1)

            expected_q_value = reward + self.gamma * next_q_value * (1 - done)

        td_error = expected_q_value - q_value
        return td_error.item()  # 若你要回傳單一 float 數值

    def preTrainCTN(self):
        for _ in range(self.buffer_capacity//self.batch_size//4):
            batch, _, _ = self.replay_buffer.sample(self.batch_size, return_indices=True)
            states, actions, rewards, next_states, dones, fails = map(np.array, zip(*batch))

            # 將 numpy 陣列轉換成 tensor
            states = torch.FloatTensor(states).to(self.device)
            actions = torch.tensor(actions, dtype=torch.int64, device=self.device)
            rewards = torch.FloatTensor(rewards).to(self.device)
            next_states = torch.FloatTensor(next_states).to(self.device)
            dones = torch.FloatTensor(dones).to(self.device)
            fails = torch.FloatTensor(fails).to(self.device)
            weight = torch.FloatTensor(weight).to(self.device)

            # CTN 更新：
            self.ctn_net.train_step(states, actions, fails)
        self.coldstart = True
        
    def train(self, episode, num_episodes):
        # 當記憶體中的經驗不足時，不進行訓練 DDQN
        if len(self.replay_buffer) < ((self.buffer_capacity) / 2):
            return 
        
        # 冷啟動 CTN 輔助
        if self.coldstart:
            self.preTrainCTN()
            return
        else:
            self.ADF_weight = ADF.ADFweightADjust(num_episodes, episode)
            

        batch, weight, indices = self.replay_buffer.sample(self.batch_size, return_indices=True)
        states, actions, rewards, next_states, dones, fails = map(np.array, zip(*batch))
        
        # 將 numpy 陣列轉換成 tensor
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.tensor(actions, dtype=torch.int64, device=self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        fails = torch.FloatTensor(fails).to(self.device)

        weight = torch.FloatTensor(weight).to(self.device)

        # CTN 更新：
        self.ctn_net.train_step(states, actions, fails)
        
        # 取得目前 Q 值
        q_values = self.online_network(states)
        q_value = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # DDQN 更新
        with torch.no_grad():
            next_q_values = self.online_network(next_states)
            next_actions = next_q_values.argmax(dim=1)
            next_q_target_values = self.target_network(next_states)
            next_q_value = next_q_target_values.gather(1, next_actions.unsqueeze(1)).squeeze(1)
            expected_q_value = rewards + self.gamma * next_q_value * (1 - dones)
        
        # 損失函數
        loss = nn.MSELoss(reduction='none')(q_value, expected_q_value)
        loss_mean = (loss * weight).mean()

        # 反向傳播
        self.optimizer.zero_grad()
        loss_mean.backward()
        torch.nn.utils.clip_grad_norm_(self.online_network.parameters(), self.clip_value)
        self.optimizer.step()

        # 訓練後用新網路重新計算 TD error 並更新優先級
        with torch.no_grad():
            new_q_values = self.online_network(states)
            new_q_value = new_q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
            new_td_error = (expected_q_value - new_q_value).detach().cpu().numpy()
        self.replay_buffer.update_priorities(indices, new_td_error)

        return loss_mean.item()
