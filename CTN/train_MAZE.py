import torch
import matplotlib.pyplot as plt
import Maze_20 as env
from Agent import AgentsManager
import Trainging_Log as TL
import yaml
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
<<<<<<< Updated upstream:CTN/train_MAZE.py

    # 儲存圖片
    save_path = TL.get_log_filename(base="training_results_", extension=".png", dir_pos="./CTN/result_figure")
=======
    save_path = TL.get_log_filename(base="training_results_", extension=".png", dir_pos="./CTN_DDQN/result_figure")
>>>>>>> Stashed changes:CTN_DDQN/train_MAZE.py
    plt.savefig(save_path, dpi=300)
    print(f"Training results saved as {save_path}")
    plt.show()

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device} device")

<<<<<<< Updated upstream:CTN/train_MAZE.py
    # 讀取 YAML 配置檔
    with open("CTN\\Hyperparameter.yaml", "r", encoding="utf-8") as file:
=======
    with open("CTN_DDQN\\Hyperparameter.yaml", "r", encoding="utf-8") as file:
>>>>>>> Stashed changes:CTN_DDQN/train_MAZE.py
        config = yaml.safe_load(file)

    # 讀取超參數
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
<<<<<<< Updated upstream:CTN/train_MAZE.py
    done_str = ""
    TL.file_write(log_file, parameters_line)
    
    # 建立新 Maze 環境（含牆壁、目標區域、兩 Agent 與物件搬運）
    Maze = env.MazeEnv()
    actions = Maze.actions  # ['forward', 'backward', 'left', 'right']
=======
    TL.file_write(log_file, "CTN Training Carring-Stick 15\n\n")
    TL.file_write(log_file, yaml.dump(config))

    Maze = env.MazeEnv(render_mode=False)
    actions = Maze.actions
    obs = Maze.reset()

    agents_manager = AgentsManager(
        num_agents=2,
        state_size=len(obs),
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
>>>>>>> Stashed changes:CTN_DDQN/train_MAZE.py

    steps_history = []
    loss_history = []

<<<<<<< Updated upstream:CTN/train_MAZE.py
    # 建立兩個 DDQN 智能體，各自管理自己的狀態與重放記憶體
    agent1 = Agent.DDQNAgent(
        state=agent1_state,
        actions=actions,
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
        clip_value=clip_value,
        num_episodes=num_episodes,
        )

    agent2 = Agent.DDQNAgent(
        state=agent2_state,
        actions=actions,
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
        clip_value=clip_value,
        num_episodes=num_episodes,
        )
    
    # 訓練迴圈
=======
>>>>>>> Stashed changes:CTN_DDQN/train_MAZE.py
    for episode in range(num_episodes):
        obs = Maze.reset()

        total_reward_episode = 0
        episode_loss_sum = 0
        steps_in_episode = 0

        for step in range(max_steps):
            actions_index = agents_manager.select_actions(obs, epsilon, num_episodes, episode)
            next_obs, rewards, done, fail = Maze.take_action(*actions_index)
            total_reward_episode += np.mean(rewards)

            agents_manager.store_transitions(obs, actions_index, rewards, next_obs, done, fail)

            if step % 4 == 0:
                loss = agents_manager.update()
            else:
                loss = 0

            episode_loss_sum += np.mean(loss)
            obs = next_obs
            steps_in_episode += 1
            if done:
                done_str = (f"---------Episode {episode+1} done in {step+1} steps----------\n")
                break

        if epsilon > epsilon_min:
            epsilon*=epsilon_decay

        episode_loss_avg = episode_loss_sum / steps_in_episode
        steps_history.append(steps_in_episode)
        loss_history.append(episode_loss_avg)

        log_line = (f"Episode {episode+1}: total reward = {total_reward_episode:3.3f}, "
<<<<<<< Updated upstream:CTN/train_MAZE.py
              f"epsilon = {agent1.epsilon:3.3f}, "
              f"loss_avg = {episode_loss_avg:3.3f}\n") + done_str
        done_str = ""
=======
                    f"epsilon = {epsilon:3.3f}, "
                    f"loss_avg = {episode_loss_avg:3.3f}, steps: {steps_in_episode}\n")
>>>>>>> Stashed changes:CTN_DDQN/train_MAZE.py
        TL.file_write(log_file, log_line)

    plot_result(steps_history, loss_history)

    # 測試已訓練好的 Agent
    state = Maze.reset()
    agent1.state = state[0]
    agent2.state = state[1]
    done = False
    print("Start Test Agent...")
    for step in range(max_steps):
        action1_index = agent1.choose_action(agent1.state)
        action2_index = agent2.choose_action(agent2.state)
        action1 = actions[action1_index]
        action2 = actions[action2_index]
        next_state, reward, done, fail = Maze.take_action(action1, action2)
        agent1.state = next_state[0]
        agent2.state = next_state[1]
        log_line = f"Episode {step+1}---> Agent1 :{action1}, Agent2:{action2}\n"
        TL.file_write(log_file, log_line)
    
        if done:
            log_line = f"Arrive !!\n"
            TL.file_write(log_file, log_line)
            break
        elif fail:
            log_line = f"Fail !!\n"
            TL.file_write(log_file, log_line)
            break
    
    # 最後顯示最終環境狀態
    Maze.render()

    log_file.close()
<<<<<<< Updated upstream:CTN/train_MAZE.py

    # # 測試已訓練好的 Agent
    # state = Maze.reset()
    # agent1.state = state[0]
    # agent2.state = state[1]
    # done = False
    # print("Start Test Agent...")
    # for step in range(max_steps):
    #     state1_tensor = torch.FloatTensor(agent1.state).unsqueeze(0).to(device)  # shape: [1, self.state_size]
    #     state2_tensor = torch.FloatTensor(agent2.state).unsqueeze(0).to(device)  # shape: [1, self.state_size]
    #     q1 = agent1.online_network(state1_tensor)
    #     c1 = agent1.ctn_net.evaluate_C(state1_tensor).view(-1,4)
    #     q2 = agent1.online_network(state2_tensor)
    #     c2 = agent1.ctn_net.evaluate_C(state2_tensor).view(-1,4)

    #     print(f"step: {step}")
    #     print(f'state1:{agent1.state}, state2:{agent2.state}')
    #     print('------------------')

    #     print(f'current q1: {q1}')
    #     print(f'current c1: {c1}')
    #     print(f'ADF1: {ADF.action_decision_fun(q1,  c1)}')
    #     print('------------------')
    #     print(f'current q2: {q2}')
    #     print(f'current c2: {c2}')
    #     print(f'ADF2: {ADF.action_decision_fun(q2,  c2)}')
    #     print('------------------')

    #     action1_index = input("Agent1 action: ")
    #     action2_index = input("Agent2 action: ")
    #     action1 = Maze.actions[int(action1_index)]
    #     action2 = Maze.actions[int(action2_index)]
    #     next_state, reward, done, fail = Maze.take_action(action1, action2)
    #     total_reward_episode = reward[0] + reward[1]
    #     agent1.state = next_state[0]
    #     agent2.state = next_state[1]

    #     print(f'state1:{next_state[0]}, state2:{next_state[1]}')
    #     print(f'reward: {total_reward_episode}')
    #     print(f'fail: {fail}\n')

    #     Maze.render()
    
    #     if done:
    #         print(f"Arrive !!\n")
    #         break
  
=======
>>>>>>> Stashed changes:CTN_DDQN/train_MAZE.py
