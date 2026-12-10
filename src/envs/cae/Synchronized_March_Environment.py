import matplotlib.pyplot as plt
import matplotlib.patches as patches

class CoordinatedAdvanceMaze:
    def __init__(self, n_agents=3, render_mode=False, max_distance=2.0):
        self.grid_size = 15
        self.n_agents = n_agents
        self.agents_pos = [[i + 0.5, 0.5] for i in range(n_agents)]  # 起始位置橫向排列
        self.done_mask = [False] * n_agents  # 每個 agent 是否已完成
        self.actions = [0, 1, 2, 3]  # ↑ ↓ ← →
        self.action_size = len(self.actions)

        self.walls = [
            (7, 0, 1, 7),
            (12, 5, 1, 5),
            (0, 10, 5, 1),
        ]

        # 改成 3x3 終點
        self.goal_zone = (12, 12, 3, 3)
        self.max_distance = max_distance

        self.fig, self.ax = plt.subplots(figsize=(8, 8))
        self.render_mode = render_mode

    def reset(self):
        self.agents_pos = [[i + 0.5, 0.5] for i in range(self.n_agents)]
        self.done_mask = [False] * self.n_agents
        return self.agents_pos

    def in_bounds(self, pos):
        x, y = pos
        return 0 <= x <= self.grid_size and 0 <= y <= self.grid_size

    def is_in_wall(self, pos):
        x, y = pos
        for wall in self.walls:
            wx, wy, w, h = wall
            if wx <= x <= wx + w and wy <= y <= wy + h:
                return True
        return False

    def is_in_goal_zone(self, pos):
        x, y = pos
        gx, gy, gw, gh = self.goal_zone
        return gx <= x <= gx + gw and gy <= y <= gy + gh

    def group_center(self, positions):
        cx = sum(p[0] for p in positions) / len(positions)
        cy = sum(p[1] for p in positions) / len(positions)
        return [cx, cy]

    def check_group_constraint(self, positions):
        center = self.group_center(positions)
        for p in positions:
            dx = p[0] - center[0]
            dy = p[1] - center[1]
            if (dx**2 + dy**2) ** 0.5 > self.max_distance:
                return False
        return True

    def take_actions(self, actions):
        orig_positions = [p.copy() for p in self.agents_pos]

        def update_pos(pos, action):
            if action == 0: pos[1] += 1
            elif action == 1: pos[1] -= 1
            elif action == 2: pos[0] -= 1
            elif action == 3: pos[0] += 1
            return pos

        # 計算新位置（完成的 agent 不動）
        new_positions = []
        for i, (p, a) in enumerate(zip(orig_positions, actions)):
            if self.done_mask[i]:
                new_positions.append(p.copy())  # 保持原地
            else:
                new_positions.append(update_pos(p.copy(), a))

        fail = False
        valid_positions = []
        for i, (pos, orig) in enumerate(zip(new_positions, orig_positions)):
            if self.done_mask[i]:
                valid_positions.append(pos)
                continue
            if not self.in_bounds(pos) or self.is_in_wall(pos):
                valid_positions.append(orig)
                fail = True
            else:
                valid_positions.append(pos)

        # --- 碰撞檢查 (包含所有 agent，但完成的因為不動不會造成換位) ---
        if len(set(tuple(p) for p in valid_positions)) < len(valid_positions):
            valid_positions = orig_positions
            fail = True

        # --- 換位檢查 (只檢查未完成的 agent之間) ---
        for i in range(self.n_agents):
            for j in range(i + 1, self.n_agents):
                if self.done_mask[i] or self.done_mask[j]:
                    continue
                if orig_positions[i] == valid_positions[j] and orig_positions[j] == valid_positions[i]:
                    valid_positions = orig_positions
                    fail = True

        # --- 群體範圍限制 (包含已完成的 agent) ---
        if not self.check_group_constraint(valid_positions):
            valid_positions = orig_positions
            fail = True

        # 更新狀態
        self.agents_pos = valid_positions

        # 更新 done_mask：踏入終點的 agent 會被標記完成
        for i, pos in enumerate(self.agents_pos):
            if not self.done_mask[i] and self.is_in_goal_zone(pos):
                self.done_mask[i] = True

        reward, done = self.compute_reward(fail)
        return self.agents_pos, reward, done, fail

    def compute_reward(self, fail=False):
        reward = -0.1
        if all(self.done_mask):
            return [50.0] * self.n_agents, True
        penalty = -10.0 if fail else 0.0
        return [reward + penalty] * self.n_agents, False

    def render(self):
        if self.render_mode:
            plt.ion()
        self.ax.clear()

        # 畫牆
        for wall in self.walls:
            x, y, w, h = wall
            self.ax.add_patch(patches.Rectangle((x, y), w, h, color="black"))

        self.ax.set_xlim(0, self.grid_size)
        self.ax.set_ylim(0, self.grid_size)
        self.ax.set_xticks(range(self.grid_size + 1))
        self.ax.set_yticks(range(self.grid_size + 1))
        self.ax.grid(True, which='both', color='gray', linestyle='--', linewidth=0.5)

        # 畫目標
        gx, gy, gw, gh = self.goal_zone
        self.ax.add_patch(patches.Rectangle((gx, gy), gw, gh, facecolor="red", edgecolor="red", zorder=1))
        self.ax.text(gx + gw / 2, gy + gh / 2, "G", color="white", fontsize=12, ha="center", va="center", zorder=2)

        # 畫 agents
        colors = ['green', 'blue', 'orange', 'purple', 'cyan']
        for i, pos in enumerate(self.agents_pos):
            color = colors[i % len(colors)]
            if self.done_mask[i]:
                self.ax.add_patch(patches.Circle(pos, 0.3, color=color, alpha=0.4))  # 已完成的淡顯
                self.ax.text(*pos, f"A{i+1}", ha="center", va="center", color='black', fontsize=10)
            else:
                self.ax.add_patch(patches.Circle(pos, 0.3, color=color))
                self.ax.text(*pos, f"A{i+1}", ha="center", va="center", color='white', fontsize=10)

        # 畫群體中心 & 範圍（包含所有 agent）
        center = self.group_center(self.agents_pos)
        self.ax.add_patch(patches.Circle(center, self.max_distance, fill=False, linestyle="--", edgecolor="red"))
        self.ax.add_patch(patches.Circle(center, 0.2, color="red"))

        self.ax.set_title(f"{self.n_agents}-Agent Coordinated Advance Maze")
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        plt.pause(0.001)


if __name__ == "__main__":
    import os
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

    Maze = CoordinatedAdvanceMaze(n_agents=3, render_mode=True, max_distance=2.5)
    done = False
    state = Maze.reset()

    while not done:
        Maze.render()
        try:
            actions = []
            for i in range(Maze.n_agents):
                action_index = int(input(f"Agent{i+1} action [0=↑,1=↓,2=←,3=→]: "))
                actions.append(Maze.actions[action_index])
        except Exception:
            print("請輸入有效的動作編號 0-3")
            continue

        state, reward, done, fail = Maze.take_actions(actions)
        print(f"State: {state}, Reward: {reward}, Done: {done}, Fail: {fail}, DoneMask={Maze.done_mask}")

    Maze.render()
    print("🎉 任務完成")
