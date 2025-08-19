import matplotlib.pyplot as plt
import matplotlib.patches as patches
import random
import math

class PreyPredatorEnv:
    def __init__(self, render_mode=False, prey_mode="random"):
        self.grid_size = 20
        self.actions = [0, 1, 2, 3]  # 0: up, 1: down, 2: left, 3: right
        self.action_size = len(self.actions)

        # Agent positions
        self.agent1_pos = [0, 0]
        self.agent2_pos = [0, 1]

        # Prey position and mode
        self.prey_pos = [15, 15]
        self.prey_mode = prey_mode
        self.prey_trajectory = [(1, 0), (0, 1), (-1, 0), (0, -1)]  # if fixed
        self.step = 0

        # Rendering
        self.fig, self.ax = plt.subplots(figsize=(6, 6))
        self.render_mode = render_mode

    def reset(self):
        self.agent1_pos = [0, 0]
        self.agent2_pos = [0, 1]
        self.prey_pos = [15,15]
        self.step = 0
        return [[self.agent1_pos, self.prey_pos], [self.agent2_pos, self.prey_pos]]

    def in_bounds(self, pos):
        x, y = pos
        return 0 <= x < self.grid_size and 0 <= y < self.grid_size

    def clamp_position(self, pos):
        x, y = pos
        x = max(0, min(self.grid_size - 1, x))
        y = max(0, min(self.grid_size - 1, y))
        return [x, y]

    def update_pos(self, pos, action):
        new_pos = pos.copy()
        if action == 0:
            new_pos[1] += 1
        elif action == 1:
            new_pos[1] -= 1
        elif action == 2:
            new_pos[0] -= 1
        elif action == 3:
            new_pos[0] += 1
        return new_pos

    def move_prey(self):
        if self.prey_mode == "random":
            moves = [(0, 1), (0, -1), (-1, 0), (1, 0), (0, 0)]
            probs = [0.15, 0.15, 0.15, 0.15, 0.4]
            dx, dy = random.choices(moves, probs)[0]
        elif self.prey_mode == "fixed":
            dx, dy = self.prey_trajectory[self.step % len(self.prey_trajectory)]
        else:
            dx, dy = (0, 0)
        new_pos = [self.prey_pos[0] + dx, self.prey_pos[1] + dy]
        if self.in_bounds(new_pos):
            self.prey_pos = new_pos

    def check_capture(self):
        count = 0
        capture = False
        for pos in [self.agent1_pos, self.agent2_pos]:
            dx = abs(pos[0] - self.prey_pos[0])
            dy = abs(pos[1] - self.prey_pos[1])
            if dx + dy <= 1:
                count += 1

        if count == 2:
            capture = True

        return capture

    def compute_reward(self, orig_agent1_pos, orig_agent2_pos):
        if self.agent1_pos == orig_agent2_pos and self.agent2_pos == orig_agent1_pos or self.agent1_pos == self.agent2_pos:
            return [-10.0, -10.0], False, True  # Collision
        if not self.in_bounds(self.agent1_pos) or not self.in_bounds(self.agent2_pos):
            return [-10.0, -10.0], False, True  # Out of bounds
        if self.check_capture():
            return [50.0, 50.0], True, False  # Success
        return [-1e-1, -1e-1], False, False  # Step penalty

    def take_action(self, action1, action2):
        # 儲存原始位置
        orig_agent1_pos = self.agent1_pos.copy()
        orig_agent2_pos = self.agent2_pos.copy()
        orig_prey_pos = self.prey_pos.copy()

        # 執行動作
        self.agent1_pos = self.update_pos(self.agent1_pos, action1)
        self.agent2_pos = self.update_pos(self.agent2_pos, action2)
        self.move_prey()
        self.step += 1

        # 計算 reward 和狀態
        reward, done, fail = self.compute_reward(orig_agent1_pos, orig_agent2_pos)

        # 如果合作失敗（fail），回到原來的位置
        if fail:
            self.agent1_pos = orig_agent1_pos
            self.agent2_pos = orig_agent2_pos

        # 返回狀態
        state = [[self.agent1_pos, self.prey_pos], [self.agent2_pos, self.prey_pos]]
        return state, reward, done, fail


    def render(self):
        if self.render_mode:
            plt.ion()
        self.ax.clear()
        self.ax.set_xlim(0, self.grid_size)
        self.ax.set_ylim(0, self.grid_size)
        self.ax.set_xticks(range(self.grid_size + 1))
        self.ax.set_yticks(range(self.grid_size + 1))
        self.ax.grid(True)

        # Draw prey
        self.ax.add_patch(patches.Circle(self.prey_pos, 0.7, color='red'))
        self.ax.text(*self.prey_pos, "Prey", ha="center", va="center", color='white')

        # Draw agents
        self.ax.add_patch(patches.Circle(self.agent1_pos, 0.7, color='green'))
        self.ax.text(*self.agent1_pos, "A1", ha="center", va="center", color='white')

        self.ax.add_patch(patches.Circle(self.agent2_pos, 0.7, color='blue'))
        self.ax.text(*self.agent2_pos, "A2", ha="center", va="center", color='white')

        self.ax.set_title("Prey–Predator Environment")
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        plt.pause(0.001)

# ------------------------------
# 測試程式（可直接跑）
if __name__ == "__main__":
    import os
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

    env = PreyPredatorEnv(render_mode=True, prey_mode="random")
    state = env.reset()
    done = False

    while not done:
        env.render()
        action1 = int(input("Agent1 action (0:up,1:down,2:left,3:right): "))
        action2 = int(input("Agent2 action (0:up,1:down,2:left,3:right): "))
        state, reward, done, fail = env.take_action(action1, action2)
        print(f"State: {state}, Reward: {reward}, Done: {done}, Fail: {fail}")
    env.render()
