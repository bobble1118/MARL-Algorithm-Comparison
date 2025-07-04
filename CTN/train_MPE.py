import torch
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import yaml
from pettingzoo.mpe import simple_spread_v3
import Agent
import Trainging_Log as TL


def smooth_curve(data, weight=0.9):
    smoothed = []
    last = data[0]
    for point in data:
        smoothed_val = last * weight + (1 - weight) * point
        smoothed.append(smoothed_val)
        last = smoothed_val
    return smoothed


def plot_result(steps_history, loss_history):
    steps_smoothed = smooth_curve(steps_history, weight=0.9)
    loss_smoothed = smooth_curve(loss_history, weight=0.9)

    plt.figure(figsize=(14, 6))
    plt.subplot(1, 2, 1)
    sns.lineplot(x=np.arange(1, len(steps_smoothed)+1), y=steps_smoothed, label='Steps per Episode', color='royalblue')
    plt.xlabel('Episode')
    plt.ylabel('Steps')
    plt.title('Steps per Episode')
    plt.grid(True)
    plt.legend()

    plt.subplot(1, 2, 2)
    sns.lineplot(x=np.arange(1, len(loss_smoothed)+1), y=loss_smoothed, label='Average Loss per Episode', color='orange')
    plt.xlabel('Episode')
    plt.ylabel('Average Loss')
    plt.title('Average Loss per Episode')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    save_path = TL.get_log_filename(base="training_results_", extension=".png", dir_pos="./CTN/result_figure")
    plt.savefig(save_path, dpi=300)
    print(f"Training results saved as {save_path}")
    plt.show()


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device} device")

    with open("CTN/Hyperparameter.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    # 讀取超參數
    num_episodes = config["num_episodes"]
    max_steps = config["max_steps"]
    epsilon_decay = config["epsilon_decay"]
    learning_rate = config["learning_rate"]
    gamma = config["gamma"]
    buffer_capacity = config["buffer_capacity"]
    batch_size = config["batch_size"]
    update_target_every = config["update_target_every"]
    ADF_weight = config["ADF_weight"]
    lambda_h = config["lambda_h"]
    lambda_l = config["lambda_l"]
    clip_value = config["clip_value"]

    parameters_line = (
        f"Hyperparameters:\n"
        f"num_episodes: {num_episodes}\n"
        f"max_steps: {max_steps}\n"
        f"epsilon_decay: {epsilon_decay}\n"
        f"learning_rate: {learning_rate}\n"
        f"gamma: {gamma}\n"
        f"buffer_capacity: {buffer_capacity}\n"
        f"batch_size: {batch_size}\n"
        f"update_target_every: {update_target_every}\n"
        f"ADF_weight: {ADF_weight}\n"
        f"lambda_h: {lambda_h}\n"
        f"lambda_l: {lambda_l}\n"
        f"clip_value: {clip_value}\n\n"
    )

    log_filename = TL.get_log_filename()
    log_file = open(log_filename, "w", encoding="utf-8")
    TL.file_write(log_file, parameters_line)

    # 初始化未封裝的 simple_spread_v3 環境
    env = simple_spread_v3.parallel_env(max_cycles=max_steps)
    env.reset()
    agent_ids = env.agents
    observation_spaces = env.observation_spaces
    action_spaces = env.action_spaces

    # 建立每個 agent 對應的 DDQNAgent
    agent_objs = {
        agent_id: Agent.DDQNAgent(
            state=np.zeros(env.observation_space(agent_id).shape[0]),
            actions=list(range(env.action_space(agent_id).n)),
            learning_rate=learning_rate,
            gamma=gamma,
            epsilon_decay=epsilon_decay,
            update_target_every=update_target_every,
            buffer_capacity=buffer_capacity,
            batch_size=batch_size,
            device=device,
            ADF_weight=ADF_weight,
            lambda_h=lambda_h,
            lambda_l=lambda_l,
            clip_value=clip_value
        )
        for agent_id in agent_ids
    }

    steps_history = []
    loss_history = []

    for episode in range(num_episodes):
        observations, infos = env.reset(seed=42)
        for agent_id in agent_ids:
            agent_objs[agent_id].state = observations[agent_id]

        total_reward = 0
        episode_loss_sum = 0
        steps = 0

        for step in range(max_steps):
            actions = {
                agent_id: agent_objs[agent_id].choose_action(agent_objs[agent_id].state)
                for agent_id in agent_ids
            }

            next_obs, rewards, terminations, truncations, infos = env.step(actions)
            dones = {
                agent_id: terminations[agent_id]
                for agent_id in agent_ids
            }

            for agent_id in agent_ids:
                agent = agent_objs[agent_id]
                agent.store_transition(
                    agent.state, actions[agent_id], rewards[agent_id], next_obs[agent_id], dones[agent_id]
                )
                if step % 4 == 0:
                    loss = agent.train()
                    episode_loss_sum += 0 if loss is None else loss
                agent.state = next_obs[agent_id]

            steps += 1
            total_reward += np.mean([rewards[aid] for aid in agent_ids])

            if all(dones.values()):
                print(f"---------Episode {episode} done in {step} steps----------\n")
                break

        steps_history.append(steps)
        loss_history.append(episode_loss_sum / steps)
        log_line = f"Episode {episode+1}: total reward = {total_reward:.3f}, loss = {episode_loss_sum / steps}\n"
        TL.file_write(log_file, log_line)

    plot_result(steps_history, loss_history)
    log_file.close()
