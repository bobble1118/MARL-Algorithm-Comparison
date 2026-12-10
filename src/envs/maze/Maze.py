import matplotlib.pyplot as plt
import matplotlib.patches as patches
import math

class MazeEnv:
    def __init__(self, agent1_start=[0.5, 0.5], agent2_start=[1.5, 0.5], render_mode = False):
        """
        初始化環境：
         - 兩個 Agent 起始位置
         - 物件初始位置與兩 Agent 端點同步（以兩端點表示）
         - 加入牆壁、網格大小及動作空間
        """
        self.grid_size = 7
        self.state_size = 2
        
        # 兩 Agent 的起始位置
        self.agent1_pos = list(agent1_start)
        self.agent2_pos = list(agent2_start)
        
        # 物件初始時兩端與 Agent 位置同步
        self.object_end1 = self.agent1_pos.copy()
        self.object_end2 = self.agent2_pos.copy()
        
        # 定義 Agent 可採取的動作
        self.actions = [0,1,2,3] #0:'forward', 1:'backward', 2:'left', 3:'right'

        self.action_size = len(self.actions)
        
        # 加入牆壁 (以 (x, y, w, h) 表示，x,y 為左下角)
        self.walls = [
            (2, 0, 1, 3),
            (0, 5, 3, 1),
            (5, 2, 1, 3)
        ]

        # 定義終點區域 (以 (x, y, w, h) 表示，x,y 為左下角)
        self.goal_zone = (5, 5, 2, 2)

        self.step = 0 # robot step times
        self.fig, self.ax = plt.subplots(figsize=(8, 8))  
        self.render_mode = render_mode  
        
    def reset(self):
        """
        重置環境，將兩 Agent 與物件端點設回起始位置
        """
        self.agent1_pos = [0.5, 0.5]
        self.agent2_pos = [1.5, 0.5]
        self.object_end1 = self.agent1_pos.copy()
        self.object_end2 = self.agent2_pos.copy()
        state = [self.agent1_pos, self.agent2_pos]
        return state

    def in_bounds(self, pos):
        """
        檢查位置是否在合法範圍內
        """
        x, y = pos
        return 0 <= x <= self.grid_size and 0 <= y <= self.grid_size

    def is_in_wall(self, pos):
        """
        檢查給定位置是否落在牆壁區域中
        """
        x, y = pos
        for wall in self.walls:
            wx, wy, w, h = wall
            if wx <= x <= wx + w and wy <= y <= wy + h:
                return True
        return False

    def is_in_goal_zone(self, pos):
        """
        檢查給定位置是否落在終點區域中
        """
        x, y = pos
        gx, gy, gw, gh = self.goal_zone
        return gx <= x <= gx + gw and gy <= y <= gy + gh

    def distance_to_goal(self, pos):
        """
        利用歐式距離計算離終點區域的距離
        """
        x, y = pos
        gx, gy, gw, gh = (0,0,0,0)
        # gx, gy, gw, gh = self.goal_zone
        return math.sqrt((gx + gw/2 -x)**2 + (gy + gh/2 -y)**2)

    def take_action(self, action1, action2):
        """
        同時接收兩個 Agent 的動作輸入，更新兩 Agent 位置，
        並判斷是否仍符合搬運條件：
          - 若其中一 Agent 移動後超出邊界或碰到牆壁，該 Agent 保持原位置
          - 搬運條件：兩 Agent 移動後必須相鄰（橫、直、斜均可，但不能重疊）
          - 若搬運成功：更新物件兩端為兩 Agent 的新位置，fall = False
          - 若搬運失敗：該 Agent 回到原位，fall = True
        """

        # 記錄原始位置
        orig_agent1 = self.agent1_pos.copy()
        orig_agent2 = self.agent2_pos.copy()
        
        # 根據動作計算新位置
        new_agent1 = self.agent1_pos.copy()
        new_agent2 = self.agent2_pos.copy()
        
        def update_pos(pos, action):
            if action == 0:
                pos[1] += 1
            elif action == 1:
                pos[1] -= 1
            elif action == 2:
                pos[0] -= 1
            elif action == 3:
                pos[0] += 1
            return pos
        
        new_agent1 = update_pos(new_agent1, action1)
        new_agent2 = update_pos(new_agent2, action2)
        
        # 檢查是否超出邊界或碰到牆壁，若是則該 Agent 不更新位置 
        fail = False

        if not self.in_bounds(new_agent1) or self.is_in_wall(new_agent1):
            new_agent1 = orig_agent1.copy()
            fail = True
        if not self.in_bounds(new_agent2) or self.is_in_wall(new_agent2):
            new_agent2 = orig_agent2.copy()
            fail = True
        
        # 檢查兩 Agent 是否相鄰（搬運成功條件）
        dx = abs(new_agent1[0] - new_agent2[0])
        dy = abs(new_agent1[1] - new_agent2[1])
        if (dx <= 1 and dy <= 1) and not (dx == 0 and dy == 0) and not (dx == 1 and dy == 1):
            # 搬運成功
            pass
        else:
            # 搬運失敗：該 Agent 保持原位置
            new_agent1 = orig_agent1.copy()
            new_agent2 = orig_agent2.copy()
            fail = True

        # 檢查 agnet 碰撞
        if orig_agent1 == new_agent2 and orig_agent2 == new_agent1:
            fail = True

        # 更新 Agent 位置
        self.agent1_pos = new_agent1
        self.agent2_pos = new_agent2

        # 搬運成功：更新物件兩端為 Agent 的新位置
        self.object_end1 = self.agent1_pos.copy()
        self.object_end2 = self.agent2_pos.copy()

        reward, done = self.compute_reward([self.agent1_pos, self.agent2_pos],[orig_agent1, orig_agent2], fail=fail)
        state = [self.agent1_pos, self.agent2_pos]

        return state, reward, done, fail

    def compute_reward(self, new_positions, prev_positions, meet_wall1=False, meet_wall2=False, fail=False):
        """
        獎勵計算函數，優化 Agent 學習效果。
        透過探索獎勵和終點獎勵引導。
        """
        # 每步基本懲罰，防止無效探索
        reward = -0.1 

        # 若成功到達目標區域，給予高額獎勵
        if self.is_in_goal_zone(new_positions[0]) and self.is_in_goal_zone(new_positions[1]):
            return [50.0, 50.0], True  # 到達終點獎勵
        
        # 碰撞牆壁或搬運失敗懲罰
        penalty = 0.0
        if fail:
            penalty = -10.0  # 撞牆或失敗懲罰

        # 最終獎勵結合基本懲罰、探索獎勵和碰撞懲罰
        final_reward = reward + penalty
        
        return [final_reward, final_reward], False

    def render(self):
        if self.render_mode:
            plt.ion()  # 啟用互動模式

        self.ax.clear()  

        # 畫牆壁
        for wall in self.walls:
            x, y, w, h = wall
            self.ax.add_patch(patches.Rectangle((x, y), w, h, color="black"))

        # 障礙物標籤
        obstacles = [(2.5, 1.4), (1.5, 5.4), (5.5, 3.4)]
        for obs in obstacles:
            self.ax.text(*obs, "Obstacles", fontsize=10, ha="center", color='white', zorder=2)

        # 網格與邊界
        self.ax.set_xlim(0, self.grid_size)
        self.ax.set_ylim(0, self.grid_size)
        self.ax.set_xticks(range(self.grid_size+1))
        self.ax.set_yticks(range(self.grid_size+1))
        self.ax.grid(True, which='both', color='gray', linestyle='--', linewidth=0.5)

        # Goal zone
        gx, gy, gw, gh = self.goal_zone
        self.ax.add_patch(patches.Rectangle((gx, gy), gw, gh, facecolor="red", edgecolor="red", zorder=1))
        self.ax.text(gx + gw/2, gy + gh/2, "G", color="white", fontsize=12, ha="center", va="center", zorder=2)

        # Agents
        self.ax.add_patch(patches.Circle(self.agent1_pos, 0.3, color='green'))
        self.ax.add_patch(patches.Circle(self.agent2_pos, 0.3, color='blue'))
        self.ax.text(*self.agent1_pos, "A1", ha="center", va="center", color='white', fontsize=12)
        self.ax.text(*self.agent2_pos, "A2", ha="center", va="center", color='white', fontsize=12)

        # 物件連線與端點
        dx = abs(self.agent1_pos[0] - self.agent2_pos[0])
        dy = abs(self.agent1_pos[1] - self.agent2_pos[1])
        if (dx <= 1 and dy <= 1) and not (dx == 0 and dy == 0):
            self.ax.add_patch(patches.Circle(self.object_end1, 0.2, color='red'))
            self.ax.add_patch(patches.Circle(self.object_end2, 0.2, color='red'))

        self.ax.plot([self.object_end1[0], self.object_end2[0]], 
                    [self.object_end1[1], self.object_end2[1]], 'r-', linewidth=4, zorder=1)

        self.ax.set_title("Environment")

        # 觸發即時更新
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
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

    agent1 = Agent.DDQNAgent(state=agent1_state, actions=actions, learning_rate=0.001, gamma=0.99, 
                              buffer_capacity=10, batch_size=1, device='cuda')
    agent2 = Agent.DDQNAgent(state=agent2_state, actions=actions, learning_rate=0.001, gamma=0.99, 
                              buffer_capacity=10, batch_size=1, device="cuda")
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
   
   