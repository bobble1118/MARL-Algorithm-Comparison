import torch

from src.algorithms.ddqn.Agent import DDQNAgent as BaseAgent, AgentsManager as BaseManager


class DDQNAgent(BaseAgent):
    """Hysteretic DDQN：TD >= 0 用 alpha_hys、TD < 0 用 beta_hys 加權（對負向更新較保守）"""

    def __init__(self, *args, alpha_hys=1.0, beta_hys=0.1, **kwargs):
        super().__init__(*args, **kwargs)
        self.alpha_hys = alpha_hys
        self.beta_hys = beta_hys

    def priority(self, td):
        return abs(td) + 1e-5

    def loss(self, td, weight):
        hys = torch.where(td >= 0, torch.full_like(td, self.alpha_hys), torch.full_like(td, self.beta_hys))
        return (weight * hys * td.pow(2)).mean()


class AgentsManager(BaseManager):
    agent_cls = DDQNAgent
