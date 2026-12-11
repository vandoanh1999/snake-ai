# Snake AI — Deep Q-Network from Scratch on Android ARM64

**Author**: VANDOANH (Doanh Van Pham) · Đồng Nai, Vietnam · 2025–2026

A complete Deep Reinforcement Learning system for multi-agent Snake, built **entirely in C++ without any ML framework**, running on a Snapdragon 7+ Gen 2 smartphone.

---

## Why This Project Exists

Most RL tutorials use PyTorch or TensorFlow. I wanted to understand what actually happens inside — so I wrote the entire DQN engine from scratch: forward pass, backpropagation, Adam optimizer, experience replay, target network, and EWC regularization. All in C++. All running on my phone.

---

## Results

### Evolution Across Generations (200 games per matchup, verified)

| Agent     | vs Random | vs Hungry BFS | vs Defensive FF |
|-----------|----------:|-------------:|----------------:|
| gen6      |     47.0% |        12.0% |           6.0%  |
| gen7      |     72.5% |        17.5% |          15.5%  |
| gen8      |     63.0% |        29.5% |          29.5%  |
| gen9      |     79.0% |        32.0% |          33.5%  |
| alpha     |     83.0% |        34.5% |          35.0%  |
| dqn_best  |     91.0% |        28.0% |          24.5%  |

**gen9 beats gen6 head-to-head by 81%** — clear evidence of multi-generation learning.

### Cross-Generation Win-Rate Matrix (200 games, 1v1)

```
           gen6   gen7   gen8   gen9
gen6         —   15.0%  41.0%  18.0%
gen7      83.0%     —   34.0%  25.0%
gen8      58.0%  41.5%     —   34.5%
gen9      81.0%  56.0%  44.0%     —
```

gen9 is the strongest of all generations, winning 81% vs gen6 and 56% vs gen7.

### Inference Speed (Snapdragon 7+ Gen 2)

| Method            | Latency/agent | Throughput   |
|-------------------|:-------------:|:------------:|
| subprocess pipe   | ~12 ms        | 83 agents/s  |
| ctypes + C lib    | ~0.009 ms     | 111,000 /s   |
| **Speedup**       | **1,370×**    |              |

---

## Technical Architecture

```
┌─────────────────────────────────────────────────────┐
│                    vd5_dqn.cpp (C++)                │
│                                                     │
│  State Encoder (27-dim)                             │
│  ├─ danger[4]        : wall/body collision per dir  │
│  ├─ food_dir[4]      : food direction flags         │
│  ├─ food_dist[2]     : normalized Manhattan dist    │
│  ├─ flood_fill[4]    : open space per dir (cap=40)  │
│  ├─ length[1]        : normalized snake length      │
│  └─ enemy_info[12]   : nearest enemy pos/dist/len   │
│                                                     │
│  QNetwork: 27 → 64 → 64 → 4 (ReLU, Linear out)     │
│                                                     │
│  Training:                                          │
│  ├─ Experience Replay  (50K buffer)                 │
│  ├─ Target Network     (sync every 500 steps)       │
│  ├─ Batch Gradient     (avg over batch, 1 Adam step)│
│  ├─ Epsilon-greedy     (1.0 → 0.05 over 3000 ep)   │
│  └─ EWC Regularization (anti-forgetting on finetune)│
└─────────────────────────────────────────────────────┘
         │  compile → libvd5.so + vd5_dqn binary
         ▼
┌─────────────────────────────────────────────────────┐
│                    Python layer                     │
│  ├─ battlesnake_arena.py  : game engine + bots      │
│  ├─ tournament_evolution.py : cross-gen benchmark   │
│  ├─ league_runner.py      : continual self-play     │
│  └─ battle_final.py       : 12-snake visualization  │
└─────────────────────────────────────────────────────┘
```

### C++ Engine — What I Implemented Without Any Library

- **MLP forward pass** — matrix multiply with ReLU/Linear activations
- **Backpropagation** — manual chain rule, gradient accumulation across batch
- **Adam optimizer** — bias-corrected moment estimates, per-weight learning rate
- **Experience Replay** — circular buffer, uniform sampling
- **Target Network** — periodic hard copy to stabilize Q-learning
- **EWC (Elastic Weight Consolidation)** — Fisher information penalty to prevent catastrophic forgetting during fine-tuning
- **Wilson 95% CI** — statistically sound model promotion (not just raw win rate)
- **Flood-fill** — O(N) open-space estimation for state encoding

---

## Multi-Agent Arena

`battle_final.py` runs a 12-snake arena with curses visualization:

```
┌──────────────────────────────────────────────────┐
│  6 × DQN agents  vs  6 × heuristic bots          │
│  Scoring: +1 kill, +3 last survivor              │
│  Board: 20×20, Battlesnake Standard rules        │
└──────────────────────────────────────────────────┘
```

Collision rules are **1:1 compatible with official Battlesnake Standard**:
- Wall + self-collision
- Body collision (tail-gap edge case handled correctly)
- Head-to-head (longer snake wins, equal → both die)

---

## Continual Self-Play League

`league_runner.py` automatically evolves agents without manual intervention:

```bash
python league_runner.py --start_gen 9 --max_gen 15 --train_episodes 5000
```

Each cycle:
1. Fine-tune challenger from current champion
2. Duel: 200 games, Wilson 95% lower bound > 50% → promote
3. Save promoted agent as `models/gen{N}/agent_a.bin`
4. Repeat

---

## Project Structure

```
snake_ai/
├── vd5_dqn.cpp              # DQN engine (C++, ~1500 lines)
├── vd5_capi_clean.cpp        # C-API export (ctypes bridge)
├── libvd5.so                 # Compiled shared library (ARM64)
├── vd5_dqn                   # Compiled binary (ARM64)
├── battlesnake_arena.py      # Python game engine + reference bots
├── tournament_evolution.py   # Cross-gen benchmark script
├── league_runner.py          # Continual self-play league
├── battle_final.py           # 12-snake curses visualization
├── dqn_agent.py              # ctypes bridge for fast inference
├── models/
│   ├── gen6/  agent_a..j.bin
│   ├── gen7/  agent_a..f.bin
│   ├── gen8/  agent_a..f.bin
│   └── gen9/  agent_a..f.bin  ← current champion
└── data/
    ├── tournament_results.json
    └── league_history.json
```

---

## How to Run

**Requirements**: Android/Termux or Linux ARM64, Python 3.9+, clang++ (to recompile).

```bash
# Run the 12-snake arena (requires terminal with colors)
python battle_final.py

# Run evolution benchmark (~5-10 min)
python tournament_evolution.py --games 200

# Start continual league from gen9
python league_runner.py --start_gen 9 --max_gen 12

# Train a new model from scratch
./vd5_dqn train --episodes=5000 --out=model_new.bin

# Duel two models
./vd5_dqn duel models/gen9/agent_a.bin model_new.bin --episodes=200

# Recompile (requires clang++ with C++17)
clang++ -O2 -std=c++17 -shared -fPIC vd5_capi_clean.cpp -o libvd5.so
clang++ -O2 -std=c++17 vd5_dqn.cpp -o vd5_dqn
```

---

## Design Decisions & Lessons

**Why C++, not PyTorch?**
Running PyTorch on Termux/ARM64 is painful and overkill for a 27-input MLP. Writing it from scratch forced me to understand every gradient computation. The result is a 194KB binary that cold-starts in milliseconds.

**Why DQN, not PPO?**
DQN was chosen for conceptual simplicity. In multi-agent settings, DQN suffers from non-stationarity (all opponents change simultaneously). PPO with a centralized critic is the natural next step.

**Why EWC?**
When fine-tuning on new rollouts, the network tends to overwrite skills learned earlier. EWC penalizes changes to high-Fisher-information weights, extending effective training lifetime without full retraining.

**What the numbers tell us**
The DQN agents (~28% vs defensive bot) are still below the flood-fill heuristic. This gap motivates the next phase: PPO with shared experience across all 6 agents.

---

## Roadmap

- [ ] PPO implementation (more stable in multi-agent)
- [ ] Centralized training with decentralized execution (CTDE)
- [ ] Self-play tournament on official Battlesnake server
- [ ] Web demo (WASM port of inference engine)

---

## About

Built on a **Realme RMX3701** (Snapdragon 7+ Gen 2, 12GB RAM, Android 14) via Termux.
No cloud, no GPU, no ML framework. Just C++, Python, and a lot of curiosity.

**Contact**: doanhvanpham48@gmail.com
