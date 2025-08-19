# Modified main script to use MADDPGAgentManager for centralized buffer storage and agent update

import torch
import matplotlib.pyplot as plt
import Maze as env
import Agent
import Trainging_Log as TL
import yaml
import seaborn as sns
import numpy as np
import os
os.environ['KMP_DUPLICATE_LIB_OK']='True'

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
    save_path = TL.get_log_filename(base="training_results_", extension=".png", dir_pos="./MADDPG/result_figure")
    plt.savefig(save_path, dpi=300)
    print(f"Training results saved as {save_path}")
    plt.show()


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device} device")

    with open("MADDPG\\Hyperparameter.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    num_episodes = config["num_episodes"]
    max_steps = config["max_steps"]
    learning_rate = config["learning_rate"]
    gamma = config["gamma"]
    tau = config["tau"]
    epsilon_decay = config["epsilon_decay"]
    buffer_capacity = config["buffer_capacity"]
    batch_size = config["batch_size"]
    clip_value = config["clip_value"]

    parameters_line = (
        f"Hyperparameters:\n"
        f"num_episodes: {num_episodes}\n"
        f"max_steps: {max_steps}\n"
        f"learning_rate: {learning_rate}\n"
        f"gamma: {gamma}\n"
        f"tau: {tau}\n"
        f"epsilon_decay: {epsilon_decay}\n"
        f"buffer_capacity: {buffer_capacity}\n"
        f"batch_size: {batch_size}\n"
        f"clip_value: {clip_value}\n\n"
    )

    log_filename = TL.get_log_filename()
    log_file = open(log_filename, "w", encoding="utf-8")
    TL.file_write(log_file, parameters_line)

    Maze = env.MazeEnv()
    actions = Maze.actions
    obs_dim = Maze.state_size
    act_dim = Maze.action_size

    agent_manager = Agent.MADDPGAgentManager(
        n_agents=2,
        obs_dim=obs_dim,
        act_dim=act_dim,
        buffer_capacity=buffer_capacity,
        batch_size=batch_size,
        learning_rate=learning_rate,
        gamma=gamma,
        tau=tau,
        device=device
    )

    steps_history = []
    loss_history = []
    epsilon = 1.0
    epsilon_min = 0.01

    for episode in range(num_episodes):
        obs_n = Maze.reset()  # list of [obs1, obs2]
        total_reward_episode = 0
        episode_loss = 0
        steps_in_episode = 0
        done_str=""

        for step in range(max_steps):
            action_indices = agent_manager.select_actions(obs_n, epsilon)
            next_obs, reward, done, fail = Maze.take_action(*action_indices)
            total_reward_episode += sum(reward) / len(reward)

            # store as single transition (CTDE)
            agent_manager.store_transition(obs_n, action_indices, reward, next_obs, [done]*2)

            obs_n = next_obs
            steps_in_episode += 1

            if done:
                done_str = (f"---------Episode {episode+1} done in {step+1} steps----------\n")
                break

            # if episode % 100 == 0:
            #     Maze.render()


        actor_loss, critic_loss = agent_manager.update()
        episode_loss_avg = (actor_loss + critic_loss) / 2 if actor_loss is not None else 0

        steps_history.append(steps_in_episode)
        loss_history.append(episode_loss_avg)
        log_line = (f"Episode {episode+1}: total reward = {total_reward_episode:3.3f}, "
                    f"epsilon = {epsilon:3.3f}, "
                    f"loss_avg = {episode_loss_avg:3.3f}, steps: {steps_in_episode}\n")
        TL.file_write(log_file, log_line)
        print(done_str, end="")

        if epsilon > epsilon_min:
            epsilon *= epsilon_decay
            epsilon *= epsilon_decay

    plot_result(steps_history, loss_history)
    log_file.close()
