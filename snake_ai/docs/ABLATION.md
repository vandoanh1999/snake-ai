# Ablation Study: Self-Play Curriculum

## Setup

All runs: 10,000 episodes, pop=8, traj_len=128, seed=42, board=20, simplified reward.
Benchmark: 100 episodes against heuristic opponents.

## Results

| Config | PPO avg_r | Greedy avg_r | Ratio | Note |
|--------|----------|-------------|-------|------|
| **baseline (selfplay ON)** | **8.08** | 5.42 | **1.49** | selfplay_start=5000 |
| no selfplay | 0.77 | 5.42 | 0.14 | selfplay_start=999999 |

## Interpretation

Self-play curriculum is **the single most impactful component** in this architecture.

Without self-play:
- Agent only learns against heuristic opponents (4 styles, deterministic)
- Policy overfits to heuristic patterns, fails to generalize
- avg_r = 0.77 — barely better than random (-0.57)

With self-play (archive opponents after ep 5000):
- Agent faces diverse behavioral partners from MAP-Elites archive
- Policy must generalize across opponent strategies
- avg_r = 8.08 — beats greedy by +49%

**Conclusion**: The MAP-Elites archive serving as a diverse opponent pool is essential.
The selfplay_start=5000 warmup period ensures enough archive diversity before curriculum activates.

## Note on Reward Scale

Results shown use the simplified reward (+1 food, -1 death, -0.01/step).
The old complex reward (food=+15, kill=+25) needed 200k eps to match greedy.
See [REWARD_FIX.md](REWARD_FIX.md).
