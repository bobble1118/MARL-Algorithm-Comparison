import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

class MazeEnv:
    def __init__(self, agent1_start=[10, 25], agent2_start=[35, 25], render_mode=False):
        """
        初始化環境：
         - 環境大小 400x400
         - 兩個大型障礙物
         - 動作步長 = 5 + N(0,1) 噪聲
        """
        self.grid_size = 400
        self.state_size = 2

        # 兩 Agent 的起始位置
        self.agent1_pos = list(agent1_start)
        self.agent2_pos = list(agent2_start)

        # 物件初始時兩端與 Agent 位置同步
        self.object_end1 = self.agent1_pos.copy()
        self.object_end2 = self.agent2_pos.copy()

        # 定義動作空間
        self.actions = [0, 1, 2, 3]  # 0:forward, 1:backward, 2:left, 3:right
        self.action_size = len(self.actions)

        # 兩個大型障礙物 (以 (x, y, w, h) 表示)
        self.walls = [
            (100, 100, 80, 120), # 大障礙物1
            (250, 200, 80, 120)  # 大障礙物2
        ]

        # 終點區域
        self.goal_zone = (350, 350, 50, 50)

        self.step = 0
        self.fig, self.ax = plt.subplots(figsize=(8, 8))
        self.render_mode = render_mode

    def reset(self):
        """重置環境"""
        self.agent1_pos = [10, 25]
        self.agent2_pos = [35, 25]
        self.object_end1 = self.agent1_pos.copy()
        self.object_end2 = self.agent2_pos.copy()
        return [self.agent1_pos, self.agent2_pos]

    def in_bounds(self, pos):
        """檢查是否在邊界內"""
        x, y = pos
        return 0 <= x <= self.grid_size and 0 <= y <= self.grid_size

    def is_in_wall(self, pos):
        """檢查是否在障礙物內"""
        x, y = pos
        for wx, wy, w, h in self.walls:
            if wx <= x <= wx + w and wy <= y <= wy + h:
                return True
        return False

    def is_in_goal_zone(self, pos):
        """檢查是否在終點"""
        x, y = pos
        gx, gy, gw, gh = self.goal_zone
        return gx <= x <= gx + gw and gy <= y <= gy + gh

    def take_action(self, action1, action2):
        """執行動作"""
        orig_agent1 = self.agent1_pos.copy()
        orig_agent2 = self.agent2_pos.copy()

        def update_pos(pos, action):
            step = np.random.normal(5, 0.5)  # 步長 + 高斯噪聲
            if action == 0:  # forward ↑
                pos[1] += step
            elif action == 1:  # backward ↓
                pos[1] -= step
            elif action == 2:  # left ←
                pos[0] -= step
            elif action == 3:  # right →
                pos[0] += step
            return [round(pos[0], 2), round(pos[1], 2)]

        new_agent1 = update_pos(orig_agent1.copy(), action1)
        new_agent2 = update_pos(orig_agent2.copy(), action2)

        fail = False
        if not self.in_bounds(new_agent1) or self.is_in_wall(new_agent1):
            new_agent1 = orig_agent1.copy()
            fail = True
        if not self.in_bounds(new_agent2) or self.is_in_wall(new_agent2):
            new_agent2 = orig_agent2.copy()
            fail = True

        # 檢查搬運條件 (必須相鄰且不重疊)
        dx = abs(new_agent1[0] - new_agent2[0])
        dy = abs(new_agent1[1] - new_agent2[1])
        if (dx <= 50 and dy <= 50) and not (dx <= 5 and dy <= 5):  # 設定鄰近範圍為30, 檢查 agnet 碰撞偵測範圍 <= 5
            pass
        else:
            new_agent1 = orig_agent1.copy()
            new_agent2 = orig_agent2.copy()
            fail = True

        # 更新位置
        self.agent1_pos = new_agent1
        self.agent2_pos = new_agent2
        self.object_end1 = new_agent1.copy()
        self.object_end2 = new_agent2.copy()

        reward, done = self.compute_reward([new_agent1, new_agent2], [orig_agent1, orig_agent2], fail)
        return [new_agent1, new_agent2], reward, done, fail

    def compute_reward(self, new_positions, prev_positions, fail=False):
        reward = -0.1
        if self.is_in_goal_zone(new_positions[0]) and self.is_in_goal_zone(new_positions[1]):
            return [50.0, 50.0], True
        if fail:
            reward = -10.0
        return [reward, reward], False

    def render(self):
        self.ax.clear()
        # 障礙物
        for wall in self.walls:
            x, y, w, h = wall
            self.ax.add_patch(patches.Rectangle((x, y), w, h, color="black"))

        # goal
        gx, gy, gw, gh = self.goal_zone
        self.ax.add_patch(patches.Rectangle((gx, gy), gw, gh, color="red"))

        # agents
        self.ax.add_patch(patches.Circle(self.agent1_pos, 5, color='green'))
        self.ax.add_patch(patches.Circle(self.agent2_pos, 5, color='blue'))
        self.ax.text(*self.agent1_pos, "A1", ha="center", va="center", color='white')
        self.ax.text(*self.agent2_pos, "A2", ha="center", va="center", color='white')

        # 物件桿子
        self.ax.plot([self.agent1_pos[0], self.agent2_pos[0]],
                     [self.agent1_pos[1], self.agent2_pos[1]], 'r-', linewidth=2)
        
        # 網格與邊界
        self.ax.set_xlim(0, self.grid_size)
        self.ax.set_ylim(0, self.grid_size)
        self.ax.grid(True, which='both', color='gray', linestyle='--', linewidth=0.5)
        self.ax.set_title("Continuous Environment 400x400")
        plt.pause(0.001)


# 測試環境 (使用範例)
if __name__ == "__main__":
    import os
    os.environ['KMP_DUPLICATE_LIB_OK']='True'
    from src.algorithms.ddqn import Agent
    Maze = MazeEnv()
    done = False
    init_state = Maze.reset()
    agent1_state = init_state[0]
    agent2_state = init_state[1]
    actions =  Maze.actions

    agent1 = Agent.DDQNAgent(state_size=len(agent1_state), actions=actions, learning_rate=0.001, gamma=0.99, agent_index=0,
                              buffer_capacity=1, batch_size=1, device='cpu')
    agent2 = Agent.DDQNAgent(state_size=len(agent2_state), actions=actions, learning_rate=0.001, gamma=0.99, agent_index=1,
                              buffer_capacity=1, batch_size=1, device="cpu")
    while not done:
        Maze.render()

        # self.actions = ['forward', 'backward', 'left', 'right']
        action1_index = input("Agent1 action: ")
        action2_index = input("Agent2 action: ")

        action1 = Maze.actions[int(action1_index)]
        action2 = Maze.actions[int(action2_index)]
        print(f"Agent1 action: {action1}, Agent2 action: {action2}")
        state, reward, done, fail = Maze.take_action(action1, action2)
        print(f"State: {state}, Reward: {reward}, Done: {done}, Fail:{fail}")
        
    Maze.render()
   