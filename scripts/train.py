#!/usr/bin/env python3
"""
Multi-Agent DDQN 系列訓練入口

Config：config/algo_configs/{algo}.yaml，CLI 參數覆蓋 num_episodes / max_steps。
請在 repo 根目錄執行。

Usage:
    python scripts/train.py --algo ddqn --env pp
    python scripts/train.py --algo ctn_ddqn --env cae --n-agents 3 --runs 6
    python scripts/train.py --algo cap_ddqn --env maze --update-every 1 --epsilon-min 0.001
    python scripts/train.py --algo hysteretic_ddqn --env pp_hysteretic --prey-mode random
"""
import os
import sys
import argparse
import importlib

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))  # repo root
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"
sys.stdout.reconfigure(encoding="utf-8")  # 中文 help / log 在 cp1252/cp950 終端不崩潰

import numpy as np
import torch
import yaml

from src.utils import Trainging_Log as TL

ALGOS = ["ddqn", "cap_ddqn", "ctn_ddqn", "hysteretic_ddqn"]
RUN_KEYS = {"num_episodes", "max_steps", "epsilon_decay"}  # 其餘 config 都傳給 AgentsManager


# ---------------------------------------------------------------------------
# 環境：每個 adapter 提供 reset() -> obs 與 step(actions) -> (obs, rewards, done, fail)
# ---------------------------------------------------------------------------
class TwoAgentEnv:
    """Maze / PreyPredator：take_action(a1, a2)"""
    def __init__(self, env):
        self.env, self.actions = env, env.actions

    def reset(self):
        return self.env.reset()

    def step(self, acts):
        return self.env.take_action(*acts)


class CAEEnv(TwoAgentEnv):
    """Coordinated Advance Maze：take_actions(list)"""
    def step(self, acts):
        return self.env.take_actions(acts)


def make_env(args):
    if args.env in ("maze", "maze_400", "maze_20"):
        mod = {"maze": "Maze", "maze_400": "Maze_400", "maze_20": "Maze_20"}[args.env]
        return TwoAgentEnv(importlib.import_module(f"src.envs.maze.{mod}").MazeEnv(render_mode=args.render))
    if args.env in ("pp", "pp_hysteretic"):
        mod = "PreyPredator_hysteretic" if args.env == "pp_hysteretic" else "PreyPredator"
        m = importlib.import_module(f"src.envs.prey_predator.{mod}")
        return TwoAgentEnv(m.PreyPredatorEnv(render_mode=args.render, prey_mode=args.prey_mode))
    if args.env == "cae":
        from src.envs.cae.Synchronized_March_Environment import CoordinatedAdvanceMaze
        return CAEEnv(CoordinatedAdvanceMaze(n_agents=args.n_agents, render_mode=args.render, max_distance=3))
    raise ValueError(args.env)


def flat(obs):
    return [np.array(o).flatten() for o in obs]


# ---------------------------------------------------------------------------
def plot_result(steps_history, loss_history, out_dir):
    import matplotlib.pyplot as plt

    def smooth(data, w=0.9):
        out, last = [], data[0]
        for x in data:
            last = last * w + (1 - w) * x
            out.append(last)
        return out

    plt.figure(figsize=(14, 6))
    for i, (data, title, color) in enumerate([(steps_history, "Steps per Episode", "royalblue"),
                                              (loss_history, "Average Loss per Episode", "orange")]):
        plt.subplot(1, 2, i + 1)
        plt.plot(np.arange(1, len(data) + 1), smooth(data), label=title, color=color)
        plt.xlabel("Episode"); plt.title(title); plt.grid(True); plt.legend()
    plt.tight_layout()
    save_path = TL.get_log_filename(base="training_results_", extension=".png", dir_pos=f"{out_dir}/result_figure")
    plt.savefig(save_path, dpi=300)
    print(f"Training results saved as {save_path}")


def save_checkpoints(manager, out_dir):
    ckpt_dir = f"{out_dir}/checkpoints"
    os.makedirs(ckpt_dir, exist_ok=True)
    for i, agent in enumerate(manager.agents):
        for name in ("online_network", "ctn_net"):
            if hasattr(agent, name):
                torch.save(getattr(agent, name).state_dict(), f"{ckpt_dir}/agent{i + 1}_{name}_final.pth")
    print(f"Checkpoints saved to {ckpt_dir}")


def train(args, config, device):
    num_episodes, max_steps = config["num_episodes"], config["max_steps"]
    out_dir = f"./results/{args.algo}"

    log_file = open(TL.get_log_filename(dir_pos=f"{out_dir}/log"), "w", encoding="utf-8")
    TL.file_write(log_file, f"{args.algo} | env={args.env} | {vars(args)}\n\n")
    TL.file_write(log_file, yaml.dump(config))

    env = make_env(args)
    obs = flat(env.reset())

    AgentsManager = importlib.import_module(f"src.algorithms.{args.algo}.Agent").AgentsManager
    manager = AgentsManager(num_agents=len(obs), state_size=len(obs[0]), actions=env.actions, device=device,
                            **{k: v for k, v in config.items() if k not in RUN_KEYS})
    is_ctn = args.algo == "ctn_ddqn"  # CTN 的 select_actions 需要 (T_total, episode)

    monitor = None
    if args.mem_report:
        from src.utils.memory_monitor import MemoryMonitor
        monitor = MemoryMonitor(manager)

    epsilon = 1.0
    steps_history, loss_history = [], []
    updating = False

    for episode in range(num_episodes):
        obs = flat(env.reset())
        total_reward, loss_sum, steps, done_str = 0.0, 0.0, 0, ""

        for step in range(max_steps):
            extra = (num_episodes, episode) if is_ctn else ()
            acts = [int(a) for a in manager.select_actions(obs, epsilon, *extra)]
            next_obs, rewards, done, fail = env.step(acts)
            next_obs = flat(next_obs)

            manager.store_transitions(obs, acts, rewards, next_obs, done, fail)
            loss = manager.update() if step % args.update_every == 0 else 0
            if not updating and np.any(loss):
                updating = True

            total_reward += np.mean(rewards)
            loss_sum += np.mean(loss) if np.size(loss) else 0.0
            obs = next_obs
            steps += 1
            if done:
                done_str = f"---------Episode {episode + 1} done in {step + 1} steps----------\n"
                break

        if epsilon > args.epsilon_min:
            epsilon *= config["epsilon_decay"]

        loss_avg = loss_sum / max(steps, 1)
        steps_history.append(steps)
        loss_history.append(loss_avg)

        line = (f"Episode {episode + 1}: total reward = {total_reward:3.3f}, epsilon = {epsilon:3.3f}, "
                f"loss_avg = {loss_avg:3.3f}, steps: {steps}\n")
        TL.file_write(log_file, line)
        print(done_str, end="")

    if monitor:
        monitor.report()
    if args.save:
        save_checkpoints(manager, out_dir)
    if args.plot:
        plot_result(steps_history, loss_history, out_dir)
    if hasattr(env.env, "close"):
        env.env.close()
    log_file.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", required=True, choices=ALGOS)
    p.add_argument("--env", required=True,
                   choices=["maze", "maze_400", "maze_20", "pp", "pp_hysteretic", "cae"])
    p.add_argument("--config", help="覆蓋用 yaml（預設 config/algo_configs/{algo}.yaml）")
    p.add_argument("--episodes", type=int, help="覆蓋 num_episodes")
    p.add_argument("--max-steps", type=int, help="覆蓋 max_steps")
    p.add_argument("--n-agents", type=int, default=4, help="cae 的 agent 數")
    p.add_argument("--prey-mode", default="fixed", choices=["fixed", "random"])
    p.add_argument("--update-every", type=int, default=4, help="每幾步更新一次網路")
    p.add_argument("--epsilon-min", type=float, default=0.0001)
    p.add_argument("--runs", type=int, default=1, help="重複訓練次數")
    p.add_argument("--render", action="store_true")
    p.add_argument("--plot", action="store_true", help="訓練結束後存訓練曲線圖")
    p.add_argument("--save", action="store_true", help="訓練結束後存模型")
    p.add_argument("--mem-report", action="store_true", help="訓練結束後輸出記憶體用量（僅 cap_ddqn）")
    args = p.parse_args()
    if args.mem_report and args.algo != "cap_ddqn":
        p.error("--mem-report 只支援 cap_ddqn（MemoryMonitor 讀取 C_table）")

    with open(f"config/algo_configs/{args.algo}.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if args.config:
        with open(args.config, "r", encoding="utf-8") as f:
            config.update(yaml.safe_load(f) or {})
    if args.episodes is not None:
        config["num_episodes"] = args.episodes
    if args.max_steps is not None:
        config["max_steps"] = args.max_steps

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device} device")
    for run in range(args.runs):
        print(f"===== Run {run + 1}/{args.runs} =====")
        train(args, config, device)


if __name__ == "__main__":
    main()
