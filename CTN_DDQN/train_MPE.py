import torch
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import yaml
from custom_simple_spread_v3 import parallel_env
from Agent import AgentsManager  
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
    steps_smoothed = smooth_curve(steps_history)
    loss_smoothed = smooth_curve(loss_history)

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
    save_path = TL.get_log_filename(base="training_results_", extension=".png", dir_pos="./CTN_DDQN/result_figure")
    plt.savefig(save_path, dpi=300)
    print(f"Training results saved as {save_path}")
    plt.show()

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device} device")

    with open("CTN_DDQN/Hyperparameter.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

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
    epsilon_min = 0.0
    epsilon = 1.0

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

    Env = parallel_env(N=3, local_ratio=0.0, max_cycles=max_steps, continuous_actions=False, render_mode=None)
    obs = Env.reset()
    agents = Env.agents
    state_size = Env.observation_space(agents[0]).shape[0]
    action_size = Env.action_space(agents[0]).n

    agent_manager = AgentsManager(
        num_agents=len(agents),
        state_size=state_size,
        actions=list(range(action_size)),
        learning_rate=learning_rate,
        gamma=gamma,
        update_target_every=update_target_every,
        ADF_weight=ADF_weight,
        buffer_capacity=buffer_capacity,
        batch_size=batch_size,
        device=device,
        lambda_h=lambda_h,
        lambda_l=lambda_l,
        clip_value=clip_value
    )

    steps_history = []
    loss_history = []

    for episode in range(num_episodes):
        obs, _ = Env.reset()
        episode_loss_sum = 0
        steps_in_episode = 0
        done = False

        for step in range(max_steps):
            action_list = agent_manager.select_actions([obs[a] for a in agents], epsilon, num_episodes, episode)
            action_dict = {agent: action_list[i] for i, agent in enumerate(agents)}

            next_obs, reward, termination, truncation, info = Env.step(action_dict)

            state_list = [obs[a] for a in agents]
            action_list = [action_dict[a] for a in agents]
            reward_list = [reward[a] for a in agents]
            next_state_list = [next_obs[a] for a in agents]
            done = any(termination[a] for a in agents)
            if info.get("fail_flag", True):
                fail = True

            agent_manager.store_transitions(state_list, action_list, reward_list, next_state_list, done, fail)

            if step % 4 == 0:
                losses = agent_manager.update()
            else:
                losses = 0

            avg_loss = np.mean(losses) if losses else 0.0
            avg_reward = np.mean(reward_list)
            episode_loss_sum += avg_loss
            steps_in_episode += 1
            obs = next_obs

            if done:
                print(f"---------Episode {episode+1} done in {step+1} steps----------")
                break

        if epsilon > epsilon_min:
            epsilon *= epsilon_decay

        episode_loss_avg = episode_loss_sum / steps_in_episode
        steps_history.append(steps_in_episode)
        loss_history.append(episode_loss_avg)

        log_line = (f"Episode {episode+1}: total_reward = {avg_reward:3.3f}, "
                    f"epsilon = {epsilon:3.3f}, "
                    f"loss_avg = {episode_loss_avg:3.3f}, steps: {steps_in_episode}\n")
        TL.file_write(log_file, log_line)

    plot_result(steps_history, loss_history)
    log_file.close()
