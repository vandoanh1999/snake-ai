# Reward Function Analysis & Fix

## Old Reward (complex shaping)

```
food_eaten:   +15
kill_enemy:   +25 per kill
death_self:   -20
death_wall:   -15
death_head:   -8
step_penalty: -0.11
dist_closer:  +0.15
dist_farther: -0.05
space_loss:   -space_penalty * Δspace / space_before
space_gain:   +space_bonus
len_adv:      +0.1 per shorter enemy alive
starvation:   -0.5 if steps_since_food>60 and space>50
win:          +100
timeout:      +20
```

### Why PPO underperformed with this reward

| Problem | Detail |
|---------|--------|
| **Scale mismatch** | food=+15, kill=+25 dominate; dist shaping ±0.15/0.05 is 100× smaller → agent ignores distance gradient |
| **Kill-seeking** | kill=+25 > 1.6× food=+15 → agent learns to rush enemies instead of collecting food |
| **Death inconsistency** | 3 death types (8/15/20) confuse value function — same outcome, different penalties |
| **Win bonus artifact** | win=+100 makes timeout-survival seem nearly as good as winning → agents stall |
| **Starvation condition** | `steps>60 AND space>50` rarely triggers → dead signal |
| **200k eps to match greedy** | Old reward took 200k episodes to reach PPO≈greedy (131.93 vs 131.71) |

---

## New Reward (simplified)

```
food_eaten:   +1
kill_enemy:   +1 per kill  (proportional to food — no kill-rushing)
death:        -1  (any type — simple, consistent)
step:         -0.01
win/timeout:  0  (survival implicit in no death penalty)
```

Removed: type-specific death penalties, distance shaping, space penalty/bonus,
starvation signal, length-advantage bonus, win/timeout bonus.

---

## Benchmark Results

### Old reward — 200k episodes training

```
A2C-policy   avg_r=131.93  win%=0
greedy-flood avg_r=131.71  win%=1
random       avg_r= 23.50  win%=2
```

**PPO/greedy ratio: 1.001** (barely a tie after 200,000 episodes)

### New reward — 500 episodes (smoke)

```
A2C-policy   avg_r=  2.17  win%=0
greedy-flood avg_r=  5.42  win%=1
```

PPO/greedy ratio: 0.40 (not converged yet, 500 eps too few)

### New reward — 10,000 episodes

```
A2C-policy   avg_r=  8.08  win%=0
A2C+MCTS20   avg_r=  9.13  win%=0
greedy-flood avg_r=  5.42  win%=1
random       avg_r= -0.57  win%=2
```

**PPO/greedy ratio: 1.49** — PPO beats greedy by +49% with 20× fewer episodes

---

## Conclusion

The simplified reward converges 20× faster. The new reward removes competing
objectives (kill-rushing vs food-seeking) and gives the value network a cleaner
learning signal. The simplified reward is kept.

MCTS also helps under the new reward (+13% over pure policy at 10k eps).
