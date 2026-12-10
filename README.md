# MARL-Algorithm-Comparison

DDQN 系列多智能體強化學習演算法比較（DDQN / CAP-DDQN / CTN-DDQN / Hysteretic-DDQN）。

## 結構

```
config/algo_configs/   各演算法超參數 (<algo>.yaml)
scripts/train.py       唯一訓練入口（argparse）
src/algorithms/<algo>/ 各演算法 Agent（ctn_ddqn 另含 CTNetwork、ADF）
src/envs/              maze / cae (Synchronized March) / prey_predator
src/networks/          Q-Network
src/utils/             ExperiencesReplay、Trainging_Log、memory_monitor
results/<algo>/        訓練 log、圖、checkpoint（不進版控）
```

## 執行

一律在 repo 根目錄執行：

```
python scripts/train.py --algo ddqn --env pp
python scripts/train.py --algo ctn_ddqn --env cae --n-agents 3 --runs 6
python scripts/train.py --algo cap_ddqn --env maze --update-every 1 --epsilon-min 0.001 --plot
python scripts/train.py --help   # 全部參數
```

- `--algo`：ddqn / cap_ddqn / ctn_ddqn / hysteretic_ddqn
- `--env`：maze / maze_400 / maze_20 / pp / pp_hysteretic / cae
- 超參數讀 `config/algo_configs/<algo>.yaml`，可用 `--config`、`--episodes`、`--max-steps` 覆蓋
