from pettingzoo.utils.conversions import aec_to_parallel
from pettingzoo.mpe._mpe_utils.simple_env import SimpleEnv
from pettingzoo.mpe._mpe_utils.core import World, Agent, Landmark
from pettingzoo.mpe._mpe_utils.scenario import BaseScenario
from gymnasium.utils import EzPickle
import numpy as np
from collections import Counter


class Scenario(BaseScenario):
    def make_world(self, N=3):
        world = World()
        world.dim_c = 2
        world.agents = [Agent() for _ in range(N)]
        world.landmarks = [Landmark() for _ in range(N)]
        self.N = N
        
        # 創建 N 個 agent 和 landmark
        for i, agent in enumerate(world.agents):
            agent.name = f"agent_{i}"
            agent.collide = True
            agent.silent = True
            agent.size = 0.3
            agent.color = np.array([0.35, 0.35, 0.85])
        
        for i, landmark in enumerate(world.landmarks):
            landmark.name = f"landmark_{i}"
            landmark.collide = False
            landmark.movable = False
            landmark.size = 0.1
            landmark.color = np.array([0.25, 0.25, 0.25])

        # 合作式任務，獎勵可設為共享    
        world.collaborative = True
        return world

    def reset_world(self, world, np_random):
        for agent in world.agents:
            agent.state.p_pos = np_random.uniform(-1, +1, world.dim_p)
            agent.state.p_vel = np.zeros(world.dim_p)
            agent.state.c = np.zeros(world.dim_c)
        for landmark in world.landmarks:
            landmark.state.p_pos = np_random.uniform(-1, +1, world.dim_p)
            landmark.state.p_vel = np.zeros(world.dim_p)

    def reward(self, agent, world):
        """
        每個 agent 的局部獎勵為：若與其他 agent 發生碰撞，扣 1 分
        """
        rew = 0
        if agent.collide:
            for a in world.agents:
                if self.is_collision(agent, a) and agent != a:
                    rew -= 1
        return rew

    def global_reward(self, world):
        """
        定義「團隊合作」總體獎勵：每個 landmark 被最近的 agent 靠近 → 減去距離。

        距離越小，reward 越大（距離為負貢獻）。
        """
        rew = 0
        for lm in world.landmarks:
            dists = [
                np.linalg.norm(a.state.p_pos - lm.state.p_pos)
                for a in world.agents
            ]
            rew -= min(dists)
        return rew

    def observation(self, agent, world):
        """
        observation：
        [agent.state.p_pos] + [landmark_i - agent] + [other_agent_i - agent]
        共 2 + 2*N_landmark + 2*(N_agents-1) 維
        """
        # 1. 自己的位置 (x0, y0)
        self_pos = agent.state.p_pos

        # 2. 每個 landmark 相對位置 (l_i - agent)
        entity_pos = [landmark.state.p_pos - self_pos for landmark in world.landmarks]

        # 3. 每個其他 agent 相對位置 (a_i - agent)
        other_agent_pos = [other.state.p_pos - self_pos for other in world.agents if other != agent]

        return np.concatenate([self_pos] + entity_pos + other_agent_pos)


    def is_collision(self, agent1, agent2):
        """
        若兩者之間距離小於總半徑，判斷為碰撞
        """
        delta_pos = agent1.state.p_pos - agent2.state.p_pos
        dist = np.linalg.norm(delta_pos)
        min_dist = agent1.size + agent2.size
        return dist < min_dist
    
    def is_joint_action_fail(self, observations):
        fail_flag = False
        agent_ids = list(observations.keys())
        landmark_targets = []
        dist_threshold = 0.5

        for agent_id in agent_ids:
            obs = observations[agent_id]
            relative_lm_pos = obs[2:2 + 2 * self.N]
            lm_positions = [np.array(relative_lm_pos[i:i+2]) for i in range(0, len(relative_lm_pos), 2)]
            lm_dists = [np.linalg.norm(pos) for pos in lm_positions]

            if all(d > dist_threshold for d in lm_dists):
                fail_flag = True

            nearest_idx = int(np.argmin(lm_dists))
            landmark_targets.append(nearest_idx)

        counts = Counter(landmark_targets)
        duplicated = [k for k, v in counts.items() if v > 1]
        if duplicated:
            fail_flag = True

        return fail_flag

    def is_task_completed(self, world):
        """
        檢查是否完成任務：

        對每個 landmark 找出距離最近的 agent

        若 N 個 landmark 對應到 N 個不同 agent → 任務完成
        """
        covered_landmarks = set()
        agent_landmark_mapping = {}

        for agent in world.agents:
            closest_landmark = None
            min_distance = float('inf')

            for landmark in world.landmarks:
                dist = np.linalg.norm(agent.state.p_pos - landmark.state.p_pos)
                if  dist < min_distance and dist < agent.size + landmark.size:
                    min_distance = dist
                    closest_landmark = landmark

            if closest_landmark is not None:
                # Check if the landmark is already claimed by another agent
                if closest_landmark not in agent_landmark_mapping:
                    agent_landmark_mapping[closest_landmark] = agent
                    covered_landmarks.add(closest_landmark)
                else:
                    # If the landmark is already claimed, check if the current agent is closer
                    existing_agent = agent_landmark_mapping[closest_landmark]
                    existing_distance = np.linalg.norm(existing_agent.state.p_pos - closest_landmark.state.p_pos)
                    if min_distance < existing_distance:
                        # The current agent is closer, so replace the existing agent
                        agent_landmark_mapping[closest_landmark] = agent    
                        covered_landmarks.add(closest_landmark)

        # The task is complete if all landmarks are covered
        return len(covered_landmarks) == len(world.landmarks)


class CustomRawEnv(SimpleEnv, EzPickle):
    def __init__(self, N=3, local_ratio=0.5, max_cycles=25, continuous_actions=False, render_mode=None):
        EzPickle.__init__(self, N, local_ratio, max_cycles, continuous_actions, render_mode)
        scenario = Scenario()
        world = scenario.make_world(N)
        super().__init__(
            scenario=scenario,
            world=world,
            max_cycles=max_cycles,
            continuous_actions=continuous_actions,
            local_ratio=local_ratio,
            render_mode=render_mode
        )
        self._scenario = scenario  # 保留 scenario 實例給 step 判斷用

# 建立 parallel API 封裝版本
def parallel_env(N=3, local_ratio=0.0, max_cycles=25, continuous_actions=False, render_mode=None):
    # 建立 base parallel env
    base_parallel_env = aec_to_parallel(CustomRawEnv(
        N=N,
        local_ratio=local_ratio,
        max_cycles=max_cycles,
        continuous_actions=continuous_actions,
        render_mode=render_mode
    ))

    def new_step(self, actions):
        from types import MethodType  # 確保這段綁定在 instance 上時可運作
        from collections import defaultdict
        import numpy as np

        rewards = defaultdict(int)
        terminations = {}
        truncations = {}
        infos = {}
        observations = {}

        for agent in self.aec_env.agents:
            if agent != self.aec_env.agent_selection:
                if self.aec_env.terminations[agent] or self.aec_env.truncations[agent]:
                    raise AssertionError(
                        f"expected agent {agent} got termination or truncation agent {self.aec_env.agent_selection}. Parallel environment wrapper expects all agent death (setting an agent's self.terminations or self.truncations entry to True) to happen only at the end of a cycle."
                    )
                else:
                    raise AssertionError(
                        f"expected agent {agent} got agent {self.aec_env.agent_selection}, Parallel environment wrapper expects agents to step in a cycle."
                    )

            obs, rew, termination, truncation, info = self.aec_env.last()
            self.aec_env.step(actions[agent])
            for ag in self.aec_env.agents:
                rewards[ag] += self.aec_env.rewards[ag]

        terminations = dict(**self.aec_env.terminations)
        truncations = dict(**self.aec_env.truncations)
        infos = dict(**self.aec_env.infos)
        observations = {
            agent: self.aec_env.observe(agent) for agent in self.aec_env.agents
        }

        while self.aec_env.agents and (
            self.aec_env.terminations[self.aec_env.agent_selection]
            or self.aec_env.truncations[self.aec_env.agent_selection]
        ):
            self.aec_env.step(None)

        self.agents = self.aec_env.agents
        fail_flag = False

        # 自訂邏輯：任務完成時給予額外獎勵，並終止所有 agent
        if hasattr(self.aec_env.unwrapped, "_scenario") and hasattr(self.aec_env.unwrapped, "world"):
            if self.aec_env.unwrapped._scenario.is_task_completed(self.aec_env.unwrapped.world):
                for agent in rewards:
                    rewards[agent] += 1.0  # 額外獎勵
                    terminations[agent] = True
            
        if hasattr(self.aec_env.unwrapped, "_scenario") and hasattr(self.aec_env.unwrapped, "world"):
            if self.aec_env.unwrapped._scenario.is_task_completed(self.aec_env.unwrapped.world):
                for agent in rewards:
                    rewards[agent] += 5.0
                    terminations[agent] = True
            else:
                if self.aec_env.unwrapped._scenario.is_joint_action_fail(observations):
                    fail_flag = True

        infos["fail_flag"] = fail_flag
        return observations, rewards, terminations, truncations, infos
    
    base_parallel_env.step = new_step.__get__(base_parallel_env, base_parallel_env.__class__)

    return base_parallel_env
