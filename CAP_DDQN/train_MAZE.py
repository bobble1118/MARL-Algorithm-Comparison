import torch
import matplotlib.pyplot as plt
import Maze as env
from Agent import DDQNAgentsManager  
import Trainging_Log as TL
import yaml
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def smooth_curve(data, weight=0.9):
    smoothed = []
    last = data[0]
    for point in data:
        smoothed_val = last * weight + (1 - weight) * point
        smoothed.append(smoothed_val)
        last = smoothed_val
    return smoothed

def plot_result(steps_history, loss_history):
    # 平滑資料
    steps_smoothed = smooth_curve(steps_history, weight=0.9)
    loss_smoothed = smooth_curve(loss_history, weight=0.9)

    plt.figure(figsize=(14, 6))

    # 畫 Steps per Episode
    plt.subplot(1, 2, 1)
    sns.lineplot(x=np.arange(1, len(steps_smoothed)+1), y=steps_smoothed, label='Steps per Episode', color='royalblue')
    plt.xlabel('Episode')
    plt.ylabel('Steps')
    plt.title('Steps per Episode')
    plt.grid(True)
    plt.legend()

    # 畫 Average Loss per Episode
    plt.subplot(1, 2, 2)
    sns.lineplot(x=np.arange(1, len(loss_smoothed)+1), y=loss_smoothed, label='Average Loss per Episode', color='orange')
    plt.xlabel('Episode')
    plt.ylabel('Average Loss')
    plt.title('Average Loss per Episode')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()

    # 儲存圖片
    save_path = TL.get_log_filename(base="training_results_", extension=".png", dir_pos="./CAP_DDQN/result_figure")
    plt.savefig(save_path, dpi=300)
    print(f"Training results saved as {save_path}")

    plt.show()

 
if __name__ == "__main__":

    # 設定運算設備：有 GPU 就用 GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device} device")

    # 讀取 YAML 配置檔
    with open("CAP_DDQN\\Hyperparameter.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    # 讀取超參數
    num_episodes        = config["num_episodes"]
    max_steps           = config["max_steps"]
    epsilon_decay       = config["epsilon_decay"]
    learning_rate       = config["learning_rate"]
    gamma               = config["gamma"]
    tau                 = config["tau"]
    buffer_capacity     = config["buffer_capacity"]
    batch_size          = config["batch_size"]
    clip_value          = config["clip_value"]

    parameters_line = (
    f"Hyperparameters:\n"
    f"num_episodes: {num_episodes}\n"
    f"max_steps: {max_steps}\n"
    f"epsilon_decay: {epsilon_decay}\n"
    f"learning_rate: {learning_rate}\n"
    f"gamma: {gamma}\n"
    f"tau: {tau}\n"
    f"buffer_capacity: {buffer_capacity}\n"
    f"batch_size: {batch_size}\n"
    f"clip_value: {clip_value}\n\n"
    )

    # 開啟 log 檔案寫入訓練紀錄
    log_filename = TL.get_log_filename()
    log_file = open(log_filename, "w", encoding="utf-8")
    done_str = ""
    TL.file_write(log_file, parameters_line)

    # 重置環境取得初始狀態 (回傳 [agent1_state, agent2_state])
    Maze = env.MazeEnv(render_mode=False)
    actions = Maze.actions
    num_agents = 2
    state = Maze.reset()
    state_size = len(state[0])  # 假設每個 agent 狀態維度相同
    epsilon = 1.0
    epsilon_min = 0.001

    # 建立 AgentManager
    agent_manager = DDQNAgentsManager(
        num_agents=num_agents,
        state_size=state_size,
        actions=actions,
        learning_rate=learning_rate,
        gamma=gamma,
        tau=tau,
        buffer_capacity=buffer_capacity,
        batch_size=batch_size,
        device=device,
        clip_value=clip_value
    )

    steps_history = []
    loss_history = []
    
    for episode in range(num_episodes):
        state = Maze.reset()
        joint_obs = state
        total_reward_episode = 0
        rewards = []
        episode_loss_sum = 0
        steps_in_episode = 0
        done_str = ""

        for step in range(max_steps):
            # 利用 CAP 選擇動作
            joint_action = agent_manager.select_actions(joint_obs, epsilon=epsilon)

            # 執行 joint action
            action_names = [actions[a] for a in joint_action]
            next_state, reward, done, fail = Maze.take_action(*action_names)

            total_reward_episode += sum(reward)
            for _ in range(num_agents):
                rewards.append(total_reward_episode)

            # 儲存 transition
            agent_manager.store_transition(joint_obs, joint_action, rewards, next_state, done, fail)

            # 訓練所有 agents
            losses = agent_manager.update()
            avg_loss = np.mean(losses) if losses else 0.0
            episode_loss_sum += avg_loss

            joint_obs = next_state
            steps_in_episode += 1
            if done:
                done_str = (f"---------Episode {episode+1} done in {step+1} steps----------\n")
                break

        # Epsilon decay
        if epsilon > epsilon_min:
                epsilon *= epsilon_decay

        episode_loss_avg = episode_loss_sum / steps_in_episode
        steps_history.append(steps_in_episode)
        loss_history.append(episode_loss_avg)
        log_line = (f"Episode {episode+1}: total reward = {total_reward_episode:3.3f}, "
                    f"epsilon = {epsilon:3.3f}, "
                    f"loss_avg = {episode_loss_avg:3.3f}, steps: {steps_in_episode}\n")
        TL.file_write(log_file, log_line)
        if done_str != "":
            print(done_str, end="")

    # 畫圖
    plot_result(steps_history, loss_history)