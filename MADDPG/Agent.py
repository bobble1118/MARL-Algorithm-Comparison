import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
<<<<<<< Updated upstream
import Network as MLP
=======
from Network import ActorNetwork, CriticNetwork
import ExperiencesReplay as Exp

>>>>>>> Stashed changes

class MADDPGAgent:
    def __init__(self, agent_id, obs_dim, act_dim, total_obs_dim, total_act_dim, lr=1e-2, gamma=0.95, tau=0.01, device='cuda'):
        self.agent_id = agent_id
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.device = device
        self.gamma = gamma
        self.tau = tau

<<<<<<< Updated upstream
        # Actor networks
        self.actor = MLP.MADDPGNetwork(obs_dim, act_dim).to(device)
        self.target_actor = MLP.MADDPGNetwork(obs_dim, act_dim).to(device)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr)

        # Critic networks (centralized)
        self.critic = MLP.MADDPGNetwork(total_obs_dim + total_act_dim, 1).to(device)
        self.target_critic = MLP.MADDPGNetwork(total_obs_dim + total_act_dim, 1).to(device)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr)
=======
        self.actor = ActorNetwork(obs_dim, act_dim).to(device)
        self.target_actor = ActorNetwork(obs_dim, act_dim).to(device)

        self.critic = CriticNetwork(total_obs_dim + total_act_dim).to(device)
        self.target_critic = CriticNetwork(total_obs_dim + total_act_dim).to(device)
        
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=learning_rate)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=learning_rate)
>>>>>>> Stashed changes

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

<<<<<<< Updated upstream
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
=======
        # 取平均作為該 transition 的 TD error
        td_error = np.mean(td_errors) + 1e-6
        return td_error
    
    def store_transition(self, obs_n, act_n, rew_n, next_obs_n, done_n):
        transition = (obs_n, act_n, rew_n, next_obs_n, done_n)
        td_error = self.TD_error(obs_n, act_n, rew_n, next_obs_n, done_n)
        self.replay_buffer.push(transition, td_error)
>>>>>>> Stashed changes

        # Target soft update
        self.soft_update(self.target_actor, self.actor)
        self.soft_update(self.target_critic, self.critic)

<<<<<<< Updated upstream
        return actor_loss.item(), critic_loss.item()
=======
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
            logits = agent.actor(obs_tensor[:, i, :])
            gumbel_acts = F.gumbel_softmax(logits, tau=0.5, hard=True)

            # 組裝 joint action
            curr_acts_onehot = []
            for j, ag in enumerate(self.agents):
                if j == i:
                    curr_acts_onehot.append(gumbel_acts)
                else:
                    logits_j = ag.actor(obs_tensor[:, j, :])
                    gumbel_j = F.gumbel_softmax(logits_j, tau=0.5, hard=True).detach()
                    curr_acts_onehot.append(gumbel_j)

            curr_act_cat = torch.cat(curr_acts_onehot, dim=1)
            q_value = agent.critic(torch.cat([obs_cat, curr_act_cat], dim=1))

            actor_loss = -q_value.mean()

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
>>>>>>> Stashed changes
