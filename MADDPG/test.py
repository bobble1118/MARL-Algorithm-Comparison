from pettingzoo.mpe import simple_spread_v3
import numpy as np

# 初始化環境
env = simple_spread_v3.parallel_env()
env.reset()

# 隨機執行一步動作
actions = {agent: env.action_space(agent).sample() for agent in env.agents}
obs, rewards, terminations, truncations, infos = env.step(actions)

for agent in env.agents:
    print(f"Agent: {agent}")
    print(f"  Obs shape: {obs[agent].shape}")
    print(f"  Reward: {rewards[agent]}")
    print(f"  Done: {terminations[agent] or truncations[agent]}")
