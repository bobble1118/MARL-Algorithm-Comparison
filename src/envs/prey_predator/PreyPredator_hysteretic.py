import matplotlib.pyplot as plt
import matplotlib.patches as patches
import random


class PreyPredatorEnv:
    """
    Cooperative Predator-Prey Grid Environment
    -------------------------------------------
    • Two predators cooperate to capture prey
    • Support random / fixed prey movement
    • Includes static rectangular obstacles
    """

    def __init__(self, render_mode=False, prey_mode="random"):

        # ===== Environment Settings =====
        self.grid_size = 20
        self.actions = [0, 1, 2, 3]  # 0: up, 1: down, 2: left, 3: right
        self.action_size = len(self.actions)

        # ===== Agent Positions =====
        self.agent1_pos = [0.5, 0.5]
        self.agent2_pos = [1.5, 0.5]

        # ===== Prey Settings =====
        self.prey_pos = [15.5, 15.5]
        self.prey_mode = prey_mode
        self.prey_trajectory = [(1, 0), (0, 1), (-1, 0), (0, -1)]
        self.step = 0

        # ===== Obstacles (x, y, width, height) =====
        self.walls = [
            (5, 5, 1, 4),
            (10, 10, 3, 1),
            (14, 2, 1, 3),
            (3, 14, 1, 3),
            (16, 15, 3, 1),
        ]

        # ===== Rendering =====
        self.fig, self.ax = plt.subplots(figsize=(6, 6))
        self.render_mode = render_mode

    # ============================================================
    # Environment Core
    # ============================================================

    def reset(self):
        """Reset environment state."""

        self.agent1_pos = [0.5, 0.5]
        self.agent2_pos = [1.5, 0.5]
        self.prey_pos = [16.5, 17.5]

        self.step = 0

        return [[self.agent1_pos, self.prey_pos],
                [self.agent2_pos, self.prey_pos]]

    # ============================================================
    # Geometry Utilities
    # ============================================================

    def in_bounds(self, pos):
        x, y = pos
        return 0 <= x < self.grid_size and 0 <= y < self.grid_size

    def in_obstacle(self, pos):
        """Check whether position is inside any obstacle."""

        x, y = pos

        for wx, wy, w, h in self.walls:
            if wx <= x <= wx + w and wy <= y <= wy + h:
                return True

        return False

    # ============================================================
    # Movement Logic
    # ============================================================

    def update_pos(self, pos, action):
        """Update position with boundary & obstacle constraint."""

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

    # ============================================================
    # Prey Movement
    # ============================================================

    def move_prey(self):

        if self.prey_mode == "random":

            moves = [(0, 1), (0, -1), (-1, 0), (1, 0), (0, 0)]
            probs = [0.2, 0.2, 0.2, 0.2, 0.2]

            for _ in range(10):
                dx, dy = random.choices(moves, probs)[0]

                new_pos = [self.prey_pos[0] + dx,
                           self.prey_pos[1] + dy]

                if self.in_bounds(new_pos) and not self.in_obstacle(new_pos):
                    self.prey_pos = new_pos
                    break

        elif self.prey_mode == "fixed":

            dx, dy = self.prey_trajectory[self.step % len(self.prey_trajectory)]

            new_pos = [self.prey_pos[0] + dx,
                       self.prey_pos[1] + dy]

            if self.in_bounds(new_pos) and not self.in_obstacle(new_pos):
                self.prey_pos = new_pos

    # ============================================================
    # Capture & Reward
    # ============================================================

    def check_capture(self):
        """Capture occurs if both agents adjacent to prey."""

        count = 0

        for pos in [self.agent1_pos, self.agent2_pos]:
            dx = abs(pos[0] - self.prey_pos[0])
            dy = abs(pos[1] - self.prey_pos[1])

            if dx + dy <= 1:
                count += 1

        return count == 2

    def compute_reward(self, orig_a1, orig_a2):

        # Meet walls
        if self.in_obstacle(self.agent1_pos) or self.in_obstacle(self.agent2_pos):
            return [-10.0, -10.0], False, True  
        
        # Collision between agents
        if self.agent1_pos == self.agent2_pos or \
           (self.agent1_pos == orig_a2 and self.agent2_pos == orig_a1):
            return [-10.0, -10.0], False, True
        
         # Out of bounds
        if not self.in_bounds(self.agent1_pos) or not self.in_bounds(self.agent2_pos):
            return [-10.0, -10.0], False, True  

        # Capture success
        if self.check_capture():
            return [50.0, 50.0], True, False

        return [-0.1, -0.1], False, False

    # ============================================================
    # Step Function
    # ============================================================

    def take_action(self, action1, action2):

        orig_a1 = self.agent1_pos.copy()
        orig_a2 = self.agent2_pos.copy()

        self.agent1_pos = self.update_pos(self.agent1_pos, action1)
        self.agent2_pos = self.update_pos(self.agent2_pos, action2)

        self.move_prey()
        self.step += 1

        reward, done, fail = self.compute_reward(orig_a1, orig_a2)

        if fail:
            self.agent1_pos = orig_a1
            self.agent2_pos = orig_a2

        state = [[self.agent1_pos, self.prey_pos],
                 [self.agent2_pos, self.prey_pos]]

        return state, reward, done, fail

    # ============================================================
    # Rendering
    # ============================================================

    def render(self):

        if self.render_mode:
            plt.ion()

        self.ax.clear()

        # Draw obstacles
        for x, y, w, h in self.walls:
            self.ax.add_patch(patches.Rectangle((x, y), w, h, color="black"))

        # Draw prey
        self.ax.add_patch(patches.Circle(self.prey_pos, 0.4, color='red'))
        self.ax.text(*self.prey_pos, "Prey", ha="center", va="center", color='white')

        # Draw agents
        self.ax.add_patch(patches.Circle(self.agent1_pos, 0.4, color='green'))
        self.ax.text(*self.agent1_pos, "A1", ha="center", va="center", color='white')

        self.ax.add_patch(patches.Circle(self.agent2_pos, 0.4, color='blue'))
        self.ax.text(*self.agent2_pos, "A2", ha="center", va="center", color='white')

        # Grid
        self.ax.set_xlim(0, self.grid_size)
        self.ax.set_ylim(0, self.grid_size)
        self.ax.set_xticks(range(self.grid_size + 1))
        self.ax.set_yticks(range(self.grid_size + 1))
        self.ax.grid(True)

        self.ax.set_title("Prey-Predator Maze")

        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        plt.pause(0.001)


# ============================================================
# Manual Test
# ============================================================

if __name__ == "__main__":

    import os
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

    env = PreyPredatorEnv(render_mode=True, prey_mode="random")

    state = env.reset()
    done = False

    while not done:
        env.render()

        a1 = int(input("Agent1 action (0:up,1:down,2:left,3:right): "))
        a2 = int(input("Agent2 action (0:up,1:down,2:left,3:right): "))

        state, reward, done, fail = env.take_action(a1, a2)

        print(f"State: {state}, Reward: {reward}, Done: {done}, Fail: {fail}")

    env.render()
