import random

import torch

from src.algorithms.ddqn.Agent import DDQNAgent as BaseAgent, AgentsManager as BaseManager, to_tensor
from src.algorithms.ctn_ddqn.ADF import action_decision_fun, ADFweightADjust
from src.algorithms.ctn_ddqn.CTNetwork import CTN


class DDQNAgent(BaseAgent):
    """CTN-DDQN：動作由 ADF（正規化 Q 與合作傾向 C 加權）決定，CTN 用 fail 訊號訓練"""

    def __init__(self, state_size, actions, agent_index, ADF_weight=0.5, lambda_h=0.9, lambda_l=0.1, **kwargs):
        super().__init__(state_size, actions, agent_index, **kwargs)
        self.ADF_weight = ADF_weight
        self.ctn_net = CTN(state_size, self.action_size, device=self.device, lambda_h=lambda_h, lambda_l=lambda_l)

    def choose_action(self, state, epsilon, T_total, episode):
        if random.random() < epsilon:
            return random.randrange(self.action_size)
        with torch.no_grad():
            s = to_tensor([state], device=self.device)
            adf = action_decision_fun(self.online_network(s), self.ctn_net(s), self.ADF_weight)
        self.ADF_weight = ADFweightADjust(T_total, episode)  # 下一次決策用的權重
        return adf.argmax(dim=1).item()

    def before_train(self, states, actions, fails):
        self.ctn_net.train_step(states, actions, fails)


class AgentsManager(BaseManager):
    agent_cls = DDQNAgent
