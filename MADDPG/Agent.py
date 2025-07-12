# Define a MADDPGAgentManager class that manages multiple agents and performs CTDE-style training

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np
import Network as MLP
import ExperiencesReplay as Exp


class MADDPGAgent:
    def __init__(self, obs_dim, act_dim, total_obs_dim, total_act_dim, learning_rate=1e-2, gamma=0.95, tau=0.01, device='cuda'):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.device = device
        self.gamma = gamma
        self.tau = tau

        self.actor = MLP.MADDPGNetwork(obs_dim, act_dim).to(device)
        self.target_actor = MLP.MADDPGNetwork(obs_dim, act_dim).to(device)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=learning_rate)

        self.critic = MLP.MADDPGNetwork(total_obs_dim + total_act_dim, 1).to(device)
        self.target_critic = MLP.MADDPGNetwork(total_obs_dim + total_act_dim, 1).to(device)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=learning_rate)

        self.hard_update(self.target_actor, self.actor)
        self.hard_update(self.target_critic, self.critic)

    def hard_update(self, target, source):
        for t, s in zip(target.parameters(), source.parameters()):
            t.data.copy_(s.data)

    def soft_update(self, target, source):
        for t, s in zip(target.parameters(), source.parameters()):
            t.data.copy_(t.data * (1.0 - self.tau) + s.data * self.tau)

    def select_action(self, obs, epsilon=0.1, eval_mode=False):
        obs = torch.FloatTensor(obs).to(self.device)
        logits = self.actor(obs)
        probs = F.softmax(logits, dim=-1)
        if eval_mode or np.random.rand() > epsilon:
            return torch.argmax(probs).item()
        else:
            dist = Categorical(probs)
            return dist.sample().item()

class MADDPGAgentManager:
    def __init__(self, n_agents, obs_dim, act_dim, buffer_capacity=80000, batch_size=32,
                 learning_rate=1e-2, gamma=0.95, tau=0.01, device='cuda'):
        self.n_agents = n_agents
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.total_obs_dim = obs_dim * n_agents
        self.total_act_dim = act_dim * n_agents
        self.device = device
        self.batch_size = batch_size

        self.agents = [MADDPGAgent(obs_dim, act_dim, self.total_obs_dim, self.total_act_dim,
                                   learning_rate, gamma, tau, device) for _ in range(n_agents)]
        self.buffer_capacity = buffer_capacity
        self.replay_buffer = Exp.PrioritizedReplayBuffer(buffer_capacity)

    def select_actions(self, obs_n, epsilon=0.1, eval_mode=False):
        return [agent.select_action(obs, epsilon, eval_mode) for agent, obs in zip(self.agents, obs_n)]

    def TD_error(self, obs_n, act_n, rew_n, next_obs_n, done_n):
        with torch.no_grad():
            obs_tensor = torch.FloatTensor([obs_n]).to(self.device)          # [1, n, obs_dim]
            act_tensor = torch.LongTensor([act_n]).to(self.device)           # [1, n]
            next_obs_tensor = torch.FloatTensor([next_obs_n]).to(self.device)
            rew_tensor = torch.FloatTensor([rew_n]).to(self.device)
            done_tensor = torch.FloatTensor([done_n]).to(self.device)

        obs_cat = obs_tensor.view(1, -1)  # [1, total_obs_dim]
        act_onehot = F.one_hot(act_tensor, num_classes=self.act_dim).float().view(1, -1)  # [1, total_act_dim]
        next_obs_cat = next_obs_tensor.view(1, -1)

        td_errors = []
        for i, agent in enumerate(self.agents):
            # 下一動作預測
            next_acts = []
            for j, ag in enumerate(self.agents):
                next_logits = ag.target_actor(next_obs_tensor[:, j, :])
                next_action = torch.argmax(next_logits, dim=-1)
                next_acts.append(F.one_hot(next_action, num_classes=self.act_dim))
            next_act_cat = torch.cat(next_acts, dim=1).float()

            # Q(s', a')
            q_next = agent.target_critic(torch.cat([next_obs_cat, next_act_cat], dim=1))
            target_q = rew_tensor[:, i].unsqueeze(1) + agent.gamma * q_next * (1 - done_tensor[:, i].unsqueeze(1))

            # Q(s, a)
            q_current = agent.critic(torch.cat([obs_cat, act_onehot], dim=1))
            td = torch.abs(target_q - q_current).item()
            td_errors.append(td)

        # 取平均作為該 transition 的 TD error
        td_error = np.mean(td_errors)
        return td_error
    
    def store_transition(self, obs_n, act_n, rew_n, next_obs_n, done_n):
        transition = (obs_n, act_n, rew_n, next_obs_n, done_n)
        td_error = self.TD_error(obs_n, act_n, rew_n, next_obs_n, done_n)
        self.replay_buffer.push(transition, td_error)

    def update(self):
        if len(self.replay_buffer) < self.buffer_capacity // 2:
            return None, None

        batch, weights, indices = self.replay_buffer.sample(self.batch_size, return_indices=True)
        obs_n, act_n, rew_n, next_obs_n, done_n = zip(*batch)

        obs_n = np.array(obs_n)
        act_n = np.array(act_n)
        next_obs_n = np.array(next_obs_n)
        rew_n = np.array(rew_n)
        done_n = np.array(done_n)

        obs_tensor = torch.FloatTensor(obs_n).to(self.device)
        act_tensor = torch.LongTensor(act_n).to(self.device)
        next_obs_tensor = torch.FloatTensor(next_obs_n).to(self.device)
        rew_tensor = torch.FloatTensor(rew_n).to(self.device)
        done_tensor = torch.FloatTensor(done_n).to(self.device)
        weights = torch.FloatTensor(weights).to(self.device)

        actor_losses = []
        critic_losses = []
        new_td_errors = []

        for i, agent in enumerate(self.agents):
            obs_cat = obs_tensor.view(self.batch_size, -1)
            act_onehot = F.one_hot(act_tensor, num_classes=self.act_dim).float().view(self.batch_size, -1)
            next_obs_cat = next_obs_tensor.view(self.batch_size, -1)

            # --- Compute target Q ---
            with torch.no_grad():
                next_acts_onehot = []
                for j, ag in enumerate(self.agents):
                    next_logits = ag.target_actor(next_obs_tensor[:, j, :])
                    next_act = torch.argmax(next_logits, dim=1)
                    next_acts_onehot.append(F.one_hot(next_act, num_classes=self.act_dim))
                next_act_cat = torch.cat(next_acts_onehot, dim=1).float().view(self.batch_size, -1)
                q_next = agent.target_critic(torch.cat([next_obs_cat, next_act_cat], dim=1))
                target_q = rew_tensor[:, i].unsqueeze(1) + agent.gamma * q_next * (1 - done_tensor[:, i].unsqueeze(1))

            current_q = agent.critic(torch.cat([obs_cat, act_onehot], dim=1))
            td_error = (target_q - current_q).detach().squeeze().cpu().numpy()
            new_td_errors.append(td_error)

            target_q = torch.clamp(target_q, -100, 100)
            critic_loss = F.mse_loss(current_q, target_q.detach(), reduction='none')
            critic_loss = (critic_loss * weights.unsqueeze(1)).mean()

            agent.critic_optimizer.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.critic.parameters(), 1.0)
            agent.critic_optimizer.step()

            # --- Actor update ---
            curr_acts_onehot = []
            for j, ag in enumerate(self.agents):
                o = obs_tensor[:, j, :]
                logits = ag.actor(o)
                a_onehot = F.gumbel_softmax(logits, hard=True)
                curr_acts_onehot.append(a_onehot if j == i else a_onehot.detach())

            curr_act_cat = torch.cat(curr_acts_onehot, dim=1).view(self.batch_size, -1)
            actor_loss = -agent.critic(torch.cat([obs_cat, curr_act_cat], dim=1)).mean()

            agent.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.actor.parameters(), 1.0)
            agent.actor_optimizer.step()

            agent.soft_update(agent.target_actor, agent.actor)
            agent.soft_update(agent.target_critic, agent.critic)

            actor_losses.append(actor_loss.item())
            critic_losses.append(critic_loss.item())

        # Compute average TD-error per sample over all agents and update buffer
        mean_td_error = np.mean(np.abs(np.stack(new_td_errors)), axis=0)
        self.replay_buffer.update_priorities(indices, mean_td_error)

        return np.mean(actor_losses), np.mean(critic_losses)