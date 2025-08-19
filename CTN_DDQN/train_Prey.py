import torch
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import os
import yaml
import PreyPredator as env
from Agent import AgentsManager
import Trainging_Log as TL

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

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

    # Read hyperparameters
    num_episodes        = config["num_episodes"]
    max_steps           = config["max_steps"]
    epsilon_decay       = config["epsilon_decay"]
    learning_rate       = config["learning_rate"]
    gamma               = config["gamma"]
    buffer_capacity     = config["buffer_capacity"]
    batch_size          = config["batch_size"]
    tau                 = config["tau"]
    ADF_weight          = config["ADF_weight"]
    lambda_h            = config["lambda_h"]
    lambda_l            = config["lambda_l"]
    clip_value          = config["clip_value"]

    log_filename = TL.get_log_filename()
    log_file = open(log_filename, "w", encoding="utf-8")

    TL.file_write(log_file, "new-CTN-DDQN Training Prey–Predator test\n")
    TL.file_write(log_file, yaml.dump(config))

    env_instance = env.PreyPredatorEnv(render_mode=True, prey_mode="fixed")
    actions = env_instance.actions
    obs = env_instance.reset()

    agents_manager = AgentsManager(
        num_agents=2,
        state_size=4, 
        actions=actions,
        learning_rate=learning_rate,
        gamma=gamma,
        tau=tau,
        buffer_capacity=buffer_capacity,
        batch_size=batch_size,
        device=device,
        ADF_weight=ADF_weight,
        lambda_h=lambda_h,
        lambda_l=lambda_l,
        clip_value=clip_value,
    )

    epsilon = 1.0
    epsilon_min = 0.0001

    steps_history = []
    loss_history = []

    for episode in range(num_episodes):
        obs = env_instance.reset()
        total_reward_episode = 0
        episode_loss_sum = 0
        steps_in_episode = 0
        done_str = ""

        for step in range(max_steps):
            agent_obs = [np.array(obs[0]).flatten(), np.array(obs[1]).flatten()]
            actions_index = agents_manager.select_actions(agent_obs, epsilon, num_episodes, episode)

            next_obs, rewards, done, fail = env_instance.take_action(*actions_index)
            next_agent_obs = [np.array(next_obs[0]).flatten(), np.array(next_obs[1]).flatten()]

            agents_manager.store_transitions(agent_obs, actions_index, rewards, next_agent_obs, done, fail)

            if step % 4 == 0:
                loss = agents_manager.update()
            else:
                loss = 0

            total_reward_episode += np.mean(rewards)
            episode_loss_sum += np.mean(loss)
            obs = next_obs
            steps_in_episode += 1

            if done:
                done_str = f"---------Episode {episode+1} done in {step+1} steps----------\n"
                break
            if episode % 1000 == 0:
                env_instance.render()

        if epsilon > epsilon_min:
            epsilon *= epsilon_decay

        avg_loss = episode_loss_sum / steps_in_episode
        steps_history.append(steps_in_episode)
        loss_history.append(avg_loss)

        log_line = (f"Episode {episode+1}: total reward = {total_reward_episode:3.3f}, "
                    f"epsilon = {epsilon:3.3f}, "
                    f"loss_avg = {avg_loss:3.3f}, steps: {steps_in_episode}\n")
        TL.file_write(log_file, log_line)
        print(done_str, end="")

    log_file.close()
    plot_result(steps_history, loss_history)
