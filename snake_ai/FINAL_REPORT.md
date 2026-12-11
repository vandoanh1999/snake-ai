# FINAL REPORT — Snake AI Overhaul

## What Was Fixed

### 1. Reward Function (docs/REWARD_FIX.md)

| | Old | New |
|-|-----|-----|
| Food | +15 | +1 |
| Kill | +25 | +1 |
| Death | -8/-15/-20 (3 types) | -1 (uniform) |
| Step | -0.11 | -0.01 |
| Distance shaping | ±0.15/0.05 | removed |
| Space shaping | complex | removed |
| Win/timeout | +100/+20 | removed |

**Result**: 20× faster convergence. Beats greedy in 10k eps vs 200k eps.

### 2. Project Restructure

```
Before: flat root (~25 files, no structure)
After:
  src/      C++ engine + Python server/arena
  tools/    ablation, elo, onnx export, visualization
  docs/     all reports and analysis
  scripts/  download_model.sh
  tests/    29 locked tests
```

### 3. Selfplay Bug Fixed

`--selfplay_start` CLI param was parsed but never passed to `MetaController`
(hardcoded as 5000). Fixed by threading through `selfplay_start_ep` field.
Ablation confirms: selfplay is **critical** (8.08 vs 0.77 without it).

### 4. Trajectory Length

Default traj_len: 32 → 128. Better credit assignment over long episodes.

### 5. 29 Tests, All Locked

Encoder contract: `tests/test_encoding.py` (24 tests) + `tests/test_model_io.py` (5 tests).
CI fails if STATE_DIM drifts between C++ and Python.

---

## PPO vs Greedy — Current Numbers

```
╔═══════════════════════════════════════════╗
║  BENCHMARK: best.evo (10k eps trained)
╠═══════════════════════════════════════════╣
║  PPO-policy      avg_r=8.08    win%=0
║  PPO+MCTS20      avg_r=9.13    win%=0
║  greedy-flood    avg_r=5.42    win%=1
║  random          avg_r=-0.57   win%=2
╚═══════════════════════════════════════════╝
```

**PPO/greedy ratio: 1.49** (+49% over greedy)

---

## Pretrained Model

GitHub Release: https://github.com/vandoanh1999/snake-ai/releases/tag/v1.0.0

```bash
make demo    # downloads model (~209KB), benchmarks in ~30 seconds
```

---

## Demo Command (60-second repro)

```bash
git clone https://github.com/vandoanh1999/snake-ai && cd snake-ai/snake_ai
make build && make demo
```

Expected output: PPO avg_r=8.08, greedy avg_r=5.42.

---

## Still Missing for 10/10

| Gap | Effort |
|-----|--------|
| **win%=0** — PPO never eliminates all opponents | reward for kill completion |
| **World model unreliable** — MCTS only +13% | pre-train world model separately |
| **No GPU path** | BLAS or simple GPU port |
| **Ablation study incomplete** — only 1 of 5 configs | run full ablation_runner.py |
| **No opponent modeling** | predict enemy moves from history |
