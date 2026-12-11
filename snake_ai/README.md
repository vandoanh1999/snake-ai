# Snake AI — Population-Based RL from Scratch on Android ARM64

![6 RL agents vs 6 bots](docs/demo.gif)

**Author**: Doanh Van Pham (vandoanh1999) · Vietnam · 2025–2026  
**Stack**: C++17 · Python 3.11 · No ML frameworks — everything implemented from scratch

A complete multi-agent Snake AI system built without PyTorch or TensorFlow — forward pass,
backpropagation, Adam optimizer, PPO, MAP-Elites, and MCTS all hand-coded in C++, running
on a Snapdragon 7+ Gen 2 smartphone.

---

## Quickstart (3 commands)

```bash
make build                 # compile C++ engine (~5s)
make demo                  # download pretrained model, benchmark vs greedy
make test                  # run all tests (encoding + model I/O)
```

**Expected demo output:**
```
║  PPO-policy   avg_r=8.08   win%=0
║  PPO+MCTS20   avg_r=9.13   win%=0
║  greedy-flood avg_r=5.42   win%=1
║  random       avg_r=-0.57  win%=2
```

PPO beats greedy flood by **+49%** after only 10k training episodes.

---

## Architecture

### Training Algorithm: PPO

- Proximal Policy Optimization with clipped objective (ε=0.2)
- GAE advantage estimation (γ=0.97, λ=0.95)
- 4 mini-epochs per trajectory, batch size 8
- Trajectory length: 128 steps (full episode coverage)

### Population-Based Training (PBT)

- 16 parallel agents with diversified hyperparameters
- Bottom 25% replaced by top 25% every 500 episodes + perturbation ×U(0.8,1.2)
- MetaController: per-agent LR/entropy adaptation based on fitness trend

### MAP-Elites Archive

- 10×10 behavioral diversity grid
- Descriptors: food efficiency (BC_x) × survival rate (BC_y)
- Novelty bonus via k-NN (k=5) on behavioral descriptor history
- Archive used as opponent pool for self-play curriculum

### 48-Dimensional State Space

| Dims | Feature |
|------|---------|
| 0–3  | Danger flags UDLR (wall/body/enemy) |
| 4–9  | Food direction (4 flags + 2 distances) |
| 10–13 | Flood-fill space UDLR |
| 14   | My length / board² |
| 15–20 | Nearest enemy (pos, dist, length ratio, head-adjacent flag) |
| 21–24 | Dangerous move flags (move leads into larger enemy) |
| 25   | Fraction of enemies alive |
| 26   | Starvation signal |
| 27–34 | 2nd and 3rd nearest enemies |
| 35–38 | Food competition UDLR |
| 39–42 | Deep lookahead space (flood from 2 steps UDLR) |
| 43–47 | Board meta-features (occupation, length ratio, food density, progress) |

### World Model + MCTS

- World model: 52→128→128→{48 delta + 3 aux classifiers}
- MCTS: UCB selection, policy head rollouts, value head backprop
- Provides +13% improvement over pure policy at test time

---

## Results

### PPO vs Greedy Flood (100 episodes, `make demo`)

| Agent | avg_reward | win% | trained_on |
|-------|-----------|------|------------|
| **PPO policy** | **8.08** | 0% | 10k eps |
| PPO + MCTS20 | 9.13 | 0% | 10k eps |
| Greedy flood | 5.42 | 1% | — |
| Random | -0.57 | 2% | — |

**Reward scale**: +1 food, -1 death, -0.01/step, +1 kill

### Reward Function History

The original complex reward (food=+15, kill=+25, distance shaping) needed **200k episodes**
to match greedy (131.93 vs 131.71). The simplified reward converges to beat greedy in
**10k episodes** — 20× faster. See [docs/REWARD_FIX.md](docs/REWARD_FIX.md).

---

## Repository Structure

```
snake_ai/
├── src/
│   ├── snake_evo.cpp          # C++ engine (PPO, PBT, MAP-Elites, MCTS)
│   ├── battlesnake_server.py  # Flask server for Battlesnake API
│   ├── battlesnake_arena.py   # Local arena for 1v1 testing
│   └── battle_final.py        # Clean battle logic (no sabotage/demo hacks)
├── tests/
│   ├── test_encoding.py       # 24 tests locking encoder to 48-dim contract
│   └── test_model_io.py       # 5 tests: train→save→load→export pipeline
├── tools/
│   ├── ablation_runner.py     # Automated ablation study runner
│   ├── elo_tracker.py         # Elo rating with Wilson CI
│   ├── onnx_export.py         # Export weights to ONNX for inference
│   └── map_elites_viz.py      # Archive visualization (ASCII + matplotlib)
├── docs/
│   ├── REWARD_FIX.md          # Why simplified reward beats complex shaping
│   ├── ENCODER_FIX.md         # How encoding drift was eliminated
│   └── ABLATION.md            # Selfplay curriculum ablation results
├── scripts/
│   └── download_model.sh      # Download pretrained model from GitHub Release
├── Makefile                   # build, test, train-smoke, demo, smoke
├── Dockerfile                 # python:3.11-slim + clang, runs make test
└── requirements.txt
```

---

## Limitations (Honest)

- **Win rate = 0%**: Even though PPO beats greedy on avg_reward, it rarely eliminates
  all opponents. The kill mechanism is not well-learned yet.
- **ARM64 only** by default (`-march=armv8.4-a`). Override: `make build CXXFLAGS="-O2 -std=c++17"`
- **MCTS unreliable**: World model accuracy is ~70% — MCTS helps at eval time but
  the benefit disappears on longer games.
- **No GPU**: All training runs on CPU. 10k episodes takes ~3 minutes on Snapdragon 7+ Gen 2.

---

## Roadmap

- [ ] Win rate improvement: reward shaping for kill completion
- [ ] MAML fine-tuning for different board sizes
- [ ] Opponent modeling: predict enemy moves from state history
- [ ] Distributed training (IMPALA-style actors over SSH)
- [ ] Tournament: snake_evo vs all DQN generations (gen0–gen9)

---

## Run Battlesnake Server

```bash
pip install flask
python src/battlesnake_server.py
# → http://localhost:8080
```

Compatible with [play.battlesnake.com](https://play.battlesnake.com).

---

*Built on a phone, no ML frameworks, beats greedy in 10k episodes.*
