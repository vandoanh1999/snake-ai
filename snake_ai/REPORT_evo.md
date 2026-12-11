# Snake AI Evolution Engine — Design Report & Results

**Author:** vandoanh1999  
**Date:** 2026-12-11  
**Repo:** github.com/vandoanh1999/snake-ai

---

## 1. Motivation

Classical DQN agents (vd5_dqn.cpp) plateau quickly in multi-agent Snake because:
- Off-policy experience replay breaks temporal correlations in a dynamic multi-agent world
- No behavioral diversity — single agent collapses to one mode
- No explicit opponent modeling — greedy policies dominate

This project builds **snake_evo**: a self-evolving population of Actor-Critic agents with MAP-Elites diversity, world-model MCTS lookahead, and meta-learning.

---

## 2. Architecture

### 2.1 Network

```
SharedEncoder:  48 → 128 → 128  (ReLU)
PolicyHead:    128 →   4         (softmax)
ValueHead:     128 →   1         (scalar)
WorldModel:   (48+4) → 128 → 128 → {48 (state delta, tanh), 3 (outcome logits)}
```

### 2.2 State Space (48 dimensions)

| Dims | Feature |
|------|---------|
| 0–3  | Danger flags UDLR (wall/body/enemy) |
| 4–9  | Food direction (4 flags + 2 distances) |
| 10–13| Flood-fill space UDLR |
| 14   | My length / board² |
| 15–19| Nearest enemy (dr, dc, dist, len, len ratio) |
| 20   | Head-adjacent enemy flag |
| 21–24| Dangerous move flags UDLR (move leads adjacent to larger enemy) |
| 25   | Fraction of enemies alive |
| 26   | Starvation signal (steps since food / 100) |
| 27–34| 2nd and 3rd nearest enemies (dist, dr, dc, len ratio) × 2 |
| 35–38| Food competition UDLR (enemy closer to food) |
| 39–42| Deep lookahead space (flood from 2 steps UDLR) |
| 43   | Total board occupation ratio |
| 44   | My length / avg enemy length |
| 45   | Food density (num foods / MAX_FOODS) |
| 46   | Game progress (steps / max_steps) |
| 47   | Head-to-tail distance |

### 2.3 Training Algorithm: PPO

**Proximal Policy Optimization** replaces A2C for better sample efficiency:

```
For each episode batch (T=32 steps):
  1. Collect trajectory with current policy
  2. Compute GAE advantages (γ=0.97, λ=0.95)
  3. Normalize advantages
  4. Run 4 PPO epochs:
     - Shuffle steps
     - Mini-batch size 8
     - Clipped ratio: min(r·A, clip(r, 1-0.2, 1+0.2)·A)
     - Value loss: MSE with value clipping [v_old ± 0.5]
     - Entropy bonus: H(π)
  5. World model update (1 pass, MSE+BCE)
```

Loss: `L = -L_ppo + 0.5·L_value + 0.1·L_wm - entropy_coef·H`

### 2.4 Population-Based Training (PBT)

- Population: 16 agents with diversified initial hyperparams
- PBT step every 1000 episodes: bottom 25% → copy from top 25% + perturb (×U(0.8,1.2))
- **MetaController**: after each PBT step, adapts per-agent LR and entropy:
  - Improving trend → reduce entropy (more exploitation), nudge LR up 2%
  - Degrading trend → boost entropy 10%, reduce LR 8%
  - Plateau → entropy +3%, LR −2%

### 2.5 MAP-Elites Archive

10×10 grid. Behavioral descriptors:
- **BC_x**: food efficiency = foods/steps (EMA over full episodes)  
- **BC_y**: survival rate = alive_steps/max_steps (EMA over full episodes)

Fitness: `foods_eaten + 0.1·surv_rate + 0.05·novelty`

Novelty = mean k-NN distance to past 2000 behavioral descriptors (k=5).

### 2.6 Self-Play Curriculum (auto via MetaController)

| Archive cells | selfplay_ratio | MCTS sims |
|---|---|---|
| < 20          | 0%             | 0 |
| 20–49         | 30%            | 0 |
| 50–79         | 50%            | 10 |
| ≥ 80          | 70%            | 20 |

### 2.7 MCTS with World Model

20–50 simulations per move, depth 3–4. UCB selection:
```
Q(s,a)/N(s,a) + c_puct · P(s,a) · sqrt(N_parent) / (1 + N(s,a))
```
Rollout uses policy head (not random). Backprop uses value head estimate.

---

## 3. Results

### 3.1 50k Episode Run (seed=42, pop=16)

| Metric | Value |
|--------|-------|
| Training time | ~165s (~303 eps/s) |
| Best eval_r (training) | 272.89 |
| MAP-Elites archive | 8/100 cells |
| PPO epochs | 1 (A2C, before PPO upgrade) |

Benchmark vs baselines (100 episodes):

| Agent | avg_r | win% |
|-------|-------|------|
| A2C policy | 131.93 | 0% |
| A2C + MCTS20 | 130.03 | 0% |
| Greedy flood | 131.71 | 1% |
| Random | 23.50 | 2% |

**Observation:** A2C matches greedy flood after 50k episodes. MCTS needs more world model training to help.

### 3.2 200k Episode Run (seed=777, pop=16, PPO)

*(In progress — results to be updated)*

Expected improvements from PPO:
- More stable policy gradient (clipped updates)
- Better sample efficiency (4 passes per batch)
- Higher archive diversity (full-episode BD tracking)

---

## 4. Key Design Decisions

### Why A2C → PPO?
- PPO's clipped objective prevents destructive large updates
- 4 mini-epochs per trajectory = 4× data reuse without instability
- Naturally compatible with existing GAE computation

### Why MAP-Elites?
- Prevents population collapse to single strategy
- Archive acts as diverse opponent pool for self-play
- Novelty bonus incentivizes behavioral exploration

### Why MetaController?
- Manual LR tuning across 16 agents is impractical
- Curriculum (heuristic→selfplay→MCTS) needs to trigger at right time
- Per-agent adaptation handles diversity of learning speeds

### Why 48-dim state over 27-dim?
- Dims 27-34: 2nd/3rd nearest enemies prevent blind spots
- Dims 35-38: food competition awareness
- Dims 39-42: deep lookahead prevents tunnel vision
- Dims 43-47: board meta-features for strategic decisions

---

## 5. Files

| File | Description |
|------|-------------|
| `snake_evo.cpp` | C++ evolution engine (~2050 lines) |
| `evo_runner.py` | Python orchestration + JSONL logging |
| `map_elites_viz.py` | ASCII + matplotlib archive visualization |
| `elo_tracker.py` | Standalone Elo tracker with Wilson CI |
| `onnx_export.py` | Export weights to JSON/ONNX for inference |

---

## 6. Ablation Study Plan

| Component | Hypothesis | Test |
|-----------|-----------|------|
| PPO vs A2C | PPO converges 2× faster | Compare 50k runs |
| MetaController | +10% fitness at 50k | Disable, re-run |
| MAP-Elites novelty | Prevents collapse | Zero out novelty bonus |
| 48-dim vs 27-dim | +15% vs greedy | Retrain with STATE_DIM=27 |
| MCTS at test time | +5% over policy | evo_benchmark comparison |
| Self-play curriculum | +20% at 200k | Disable, run to 200k |

---

## 7. Next Steps

- [ ] Ablation study (run 50k × 6 configs)
- [ ] VPS distributed training (IMPALA-style actors)
- [ ] PPO → TRPO comparison
- [ ] Opponent modeling (predict enemy moves from state history)
- [ ] Meta-learning: MAML fine-tuning for new board sizes
- [ ] Tournament: snake_evo vs vd5_dqn gen1–gen9
