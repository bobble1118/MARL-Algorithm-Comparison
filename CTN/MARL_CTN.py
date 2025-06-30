import torch
import matplotlib.pyplot as plt
import Environment_MARL as env
import Agent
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
    save_path = TL.get_log_filename(base="training_results_", extension=".png", dir_pos="./result_figure")
    plt.savefig(save_path, dpi=300)
    print(f"Training results saved as {save_path}")

    plt.show()

 
if __name__ == "__main__":

    # 設定運算設備：有 GPU 就用 GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device} device")

    # 讀取 YAML 配置檔
    with open("Hyperparameter.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    # 讀取超參數
    num_episodes        = config["num_episodes"]
    max_steps           = config["max_steps"]
    epsilon_decay       = config["epsilon_decay"]
    learning_rate       = config["learning_rate"]
    gamma               = config["gamma"]
    buffer_capacity     = config["buffer_capacity"]
    batch_size          = config["batch_size"]
    update_target_every = config["update_target_every"]
    ADF_weight          = config["ADF_weight"]
    lambda_h            = config["lambda_h"]
    lambda_l            = config["lambda_l"]
    clip_value          = config["clip_value"]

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

    # 開啟 log 檔案寫入訓練紀錄
    log_filename = TL.get_log_filename()
    log_file = open(log_filename, "w", encoding="utf-8")
    done_str = ""
    TL.file_write(log_file, parameters_line)
    
    # 建立新 Maze 環境（含牆壁、目標區域、兩 Agent 與物件搬運）
    Maze = env.MazeEnv()
    actions = Maze.actions  # ['forward', 'backward', 'left', 'right']

    # 重置環境取得初始狀態 (回傳 [agent1_state, agent2_state])
    init_state = Maze.reset()
    agent1_state = init_state[0]
    agent2_state = init_state[1]
    steps_history = []
    loss_history = []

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
        clip_value=clip_value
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
        clip_value=clip_value
        )
    
    # 訓練迴圈
    for episode in range(num_episodes):
        # 重置環境，取得 [agent1_state, agent2_state]
        state = Maze.reset()
        agent1.state = state[0]
        agent2.state = state[1]
        
        total_reward_episode = 0
        episode_loss_sum = 0
        steps_in_episode = 0
        prev_reward = [-0.1, -0.1]

        for step in range(max_steps):
            # 各 Agent 根據自己的狀態選擇動作 (epsilon-greedy)
            action1_index = agent1.choose_action(agent1.state)
            action2_index = agent2.choose_action(agent2.state)
            
            action1 = actions[action1_index]
            action2 = actions[action2_index]

            # if step % 20 == 0:
            #     print(f"========== step {step} ===========")
            #     print(f'action1: {action1}, action2: {action2}')
            #     print(f'state1:{agent1.state}, state2:{agent2.state}')
            
            # 執行兩 Agent 的動作，更新環境，回傳新的 state, reward, done, fail
            next_state, reward, done, fail = Maze.take_action(action1, action2)

            # if step % 20 == 0:
            #     print(f'state1:{next_state[0]}, state2:{next_state[1]}')
            #     print(f'reward: {total_reward_episode}')
            #     print(f'fail: {fail}\n')

            # reward 為 [reward1, reward2]，取平均計算該步 reward
            total_reward_episode += (reward[0] + reward[1]) / 2.0
            
            # 儲存各自經驗到重放記憶體
            agent1.store_transition(agent1.state, action1_index, reward[0], next_state[0], done, fail)
            agent2.store_transition(agent2.state, action2_index, reward[1], next_state[1], done, fail)

            # 每步進行訓練更新
            if step % 4 == 0:
                loss1 = agent1.train(episode)
                loss2 = agent2.train(episode)
            if loss1 is None: loss1 = 0
            if loss2 is None: loss2 = 0

            avg_loss = (loss1 + loss2) / 2.0
            episode_loss_sum += avg_loss
                       
            # 更新 Agent 狀態
            agent1.state = next_state[0]
            agent2.state = next_state[1]
            
            steps_in_episode += 1
            if done:
                done_str = (f"---------Episode {episode+1} done in {step+1} steps----------\n")
                break

        # 更新 epsilon，逐漸降低探索率
        if agent1.epsilon > agent1.epsilon_min:
            agent1.epsilon *= agent1.epsilon_decay
            agent2.epsilon *= agent2.epsilon_decay
        
        episode_loss_avg = episode_loss_sum / steps_in_episode
        
        steps_history.append(steps_in_episode)
        loss_history.append(episode_loss_avg)
        log_line = (f"Episode {episode+1}: total reward = {total_reward_episode:3.3f}, "
              f"epsilon = {agent1.epsilon:3.3f}, "
              f"loss_avg = {episode_loss_avg:3.3f}\n") + done_str
        done_str = ""
        TL.file_write(log_file, log_line)

    # 繪製訓練結果 (Reward 與 Loss)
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
        log_line = f"Episode {step+1}---> Agent1 :{action1}, Agent2:{action2}"
        TL.file_write(log_file, log_line)
        # Maze.render()
    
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
    

