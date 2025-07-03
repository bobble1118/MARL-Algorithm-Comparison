import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import Network as MLP

class MADDPGAgent:
    def __init__(self, agent_id, obs_dim, act_dim, total_obs_dim, total_act_dim, lr=1e-2, gamma=0.95, tau=0.01, device='cuda'):
        self.agent_id = agent_id
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.device = device
        self.gamma = gamma
        self.tau = tau

        # Actor networks
        self.actor = MLP.MADDPGNetwork(obs_dim, act_dim).to(device)
        self.target_actor = MLP.MADDPGNetwork(obs_dim, act_dim).to(device)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr)

        # Critic networks (centralized)
        self.critic = MLP.MADDPGNetwork(total_obs_dim + total_act_dim, 1).to(device)
        self.target_critic = MLP.MADDPGNetwork(total_obs_dim + total_act_dim, 1).to(device)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr)

        # 初始化 target network
        self.hard_update(self.target_actor, self.actor)
        self.hard_update(self.target_critic, self.critic)

    def hard_update(self, target, source):
        for t, s in zip(target.parameters(), source.parameters()):
            t.data.copy_(s.data)

    def soft_update(self, target, source):
        for t, s in zip(target.parameters(), source.parameters()):
            t.data.copy_(t.data * (1.0 - self.tau) + s.data * self.tau)

    def select_action(self, obs, noise_scale=0.1):
        obs = torch.FloatTensor(obs).to(self.device)
        action = self.actor(obs)
        action = action.detach().cpu().numpy()
        action += noise_scale * np.random.randn(*action.shape)
        return np.clip(action, -1, 1)

    def update(self, samples, agent_idx, all_agents):
        obs, act, rew, next_obs, done = samples  # list of arrays for all agents

        # 所有 agents 的 observation & action（for centralized critic）
        obs_cat = torch.cat(obs, dim=1).to(self.device)
        act_cat = torch.cat(act, dim=1).to(self.device)
        next_obs_cat = torch.cat(next_obs, dim=1).to(self.device)

        # 本 agent 的資料
        obs_i = obs[agent_idx].to(self.device)
        act_i = act[agent_idx].to(self.device)
        rew_i = rew[agent_idx].to(self.device).unsqueeze(1)
        done_i = done[agent_idx].to(self.device).unsqueeze(1)

        # --- Critic 更新 ---
        with torch.no_grad():
            next_actions = [ag.target_actor(no) for ag, no in zip(all_agents, next_obs)]
            next_act_cat = torch.cat(next_actions, dim=1).to(self.device)
            q_next = self.target_critic(torch.cat([next_obs_cat, next_act_cat], dim=1))
            target_q = rew_i + self.gamma * q_next * (1 - done_i)

        q = self.critic(torch.cat([obs_cat, act_cat], dim=1))
        critic_loss = nn.MSELoss()(q, target_q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # --- Actor 更新 ---
        curr_actions = [ag.actor(oo) if i == agent_idx else ag.actor(oo).detach()
                        for i, (ag, oo) in enumerate(zip(all_agents, obs))]
        curr_act_cat = torch.cat(curr_actions, dim=1).to(self.device)

        actor_loss = -self.critic(torch.cat([obs_cat, curr_act_cat], dim=1)).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # Target soft update
        self.soft_update(self.target_actor, self.actor)
        self.soft_update(self.target_critic, self.critic)

        return actor_loss.item(), critic_loss.item()
