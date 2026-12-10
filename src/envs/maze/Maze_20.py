import matplotlib.pyplot as plt
import matplotlib.patches as patches

class MazeEnv:
    def __init__(self, agent1_start=[0.5, 0.5], agent2_start=[1.5, 0.5], render_mode=False):
        self.grid_size = 15  # 改為 15x15
        self.state_size = 2
        self.agent1_pos = list(agent1_start)
        self.agent2_pos = list(agent2_start)
        self.object_end1 = self.agent1_pos.copy()
        self.object_end2 = self.agent2_pos.copy()
        self.actions = [0, 1, 2, 3]  # 0:'forward', 1:'backward', 2:'left', 3:'right'
        self.action_size = len(self.actions)

        self.walls = [
            (3, 3, 1, 4),
            (7, 0, 1, 7),
            (12, 5, 1, 5),
            (0, 10, 5, 1),
            (6, 6, 3, 1),
            (10, 12, 4, 1)
        ]

        self.goal_zone = (13, 13, 2, 2)

        self.step = 0
        self.fig, self.ax = plt.subplots(figsize=(8, 8))
        self.render_mode = render_mode

    def reset(self):
        self.agent1_pos = [0.5, 0.5]
        self.agent2_pos = [1.5, 0.5]
        self.object_end1 = self.agent1_pos.copy()
        self.object_end2 = self.agent2_pos.copy()
        return [self.agent1_pos, self.agent2_pos]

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

    def take_action(self, action1, action2):
        orig_agent1 = self.agent1_pos.copy()
        orig_agent2 = self.agent2_pos.copy()

        def update_pos(pos, action):
            if action == 0: pos[1] += 1
            elif action == 1: pos[1] -= 1
            elif action == 2: pos[0] -= 1
            elif action == 3: pos[0] += 1
            return pos

        new_agent1 = update_pos(orig_agent1.copy(), action1)
        new_agent2 = update_pos(orig_agent2.copy(), action2)

        fail = False
        if not self.in_bounds(new_agent1) or self.is_in_wall(new_agent1):
            new_agent1 = orig_agent1.copy()
            fail = True
        if not self.in_bounds(new_agent2) or self.is_in_wall(new_agent2):
            new_agent2 = orig_agent2.copy()
            fail = True

        dx = abs(new_agent1[0] - new_agent2[0])
        dy = abs(new_agent1[1] - new_agent2[1])
        if (dx <= 1 and dy <= 1) and not (dx == 0 and dy == 0) and not (dx == 1 and dy == 1):
            pass
        else:
            new_agent1 = orig_agent1.copy()
            new_agent2 = orig_agent2.copy()
            fail = True

        if orig_agent1 == new_agent2 and orig_agent2 == new_agent1:
            new_agent1 = orig_agent1.copy()
            new_agent2 = orig_agent2.copy()
            fail = True

        self.agent1_pos = new_agent1
        self.agent2_pos = new_agent2
        self.object_end1 = self.agent1_pos.copy()
        self.object_end2 = self.agent2_pos.copy()
        reward, done = self.compute_reward([self.agent1_pos, self.agent2_pos], [orig_agent1, orig_agent2], fail=fail)
        return [self.agent1_pos, self.agent2_pos], reward, done, fail

    def compute_reward(self, new_positions, prev_positions, meet_wall1=False, meet_wall2=False, fail=False):
        reward = -0.1
        if self.is_in_goal_zone(new_positions[0]) and self.is_in_goal_zone(new_positions[1]):
            return [50.0, 50.0], True
        penalty = -10.0 if fail else 0.0
        return [reward + penalty, reward + penalty], False

    def render(self):
        if self.render_mode:
            plt.ion()
        self.ax.clear()
        for wall in self.walls:
            x, y, w, h = wall
            self.ax.add_patch(patches.Rectangle((x, y), w, h, color="black"))

        self.ax.set_xlim(0, self.grid_size)
        self.ax.set_ylim(0, self.grid_size)
        self.ax.set_xticks(range(self.grid_size + 1))
        self.ax.set_yticks(range(self.grid_size + 1))
        self.ax.grid(True, which='both', color='gray', linestyle='--', linewidth=0.5)

        gx, gy, gw, gh = self.goal_zone
        self.ax.add_patch(patches.Rectangle((gx, gy), gw, gh, facecolor="red", edgecolor="red", zorder=1))
        self.ax.text(gx + gw / 2, gy + gh / 2, "G", color="white", fontsize=12, ha="center", va="center", zorder=2)

        self.ax.add_patch(patches.Circle(self.agent1_pos, 0.3, color='green'))
        self.ax.add_patch(patches.Circle(self.agent2_pos, 0.3, color='blue'))
        self.ax.text(*self.agent1_pos, "A1", ha="center", va="center", color='white', fontsize=12)
        self.ax.text(*self.agent2_pos, "A2", ha="center", va="center", color='white', fontsize=12)

        dx = abs(self.agent1_pos[0] - self.agent2_pos[0])
        dy = abs(self.agent1_pos[1] - self.agent2_pos[1])
        if (dx <= 1 and dy <= 1) and not (dx == 0 and dy == 0):
            self.ax.add_patch(patches.Circle(self.object_end1, 0.2, color='red'))
            self.ax.add_patch(patches.Circle(self.object_end2, 0.2, color='red'))

        self.ax.plot([self.object_end1[0], self.object_end2[0]], 
                     [self.object_end1[1], self.object_end2[1]], 'r-', linewidth=4, zorder=1)

        self.ax.set_title("15x15 Maze Environment")
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        plt.pause(0.001)

if __name__ == "__main__":
    import os
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

    Maze = MazeEnv(render_mode=True)
    done = False
    state = Maze.reset()

    while not done:
        Maze.render()
        try:
            action1_index = int(input("Agent1 action [0=↑, 1=↓, 2=←, 3=→]: "))
            action2_index = int(input("Agent2 action [0=↑, 1=↓, 2=←, 3=→]: "))
            action1 = Maze.actions[action1_index]
            action2 = Maze.actions[action2_index]
        except Exception as e:
            print("請輸入有效的動作編號 0-3")
            continue

        state, reward, done, fail = Maze.take_action(action1, action2)
        print(f"State: {state}, Reward: {reward}, Done: {done}, Fail: {fail}")

    Maze.render()
    print(" 結束任務")
