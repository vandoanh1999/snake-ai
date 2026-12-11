#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  battle10.py  v10.1  ─  SNAKE AI  ─  SELF-ORGANIZING DISSIPATIVE ARENA      ║
║  VANDOANH Research 2025 · Snapdragon 7+ Gen 2 · AArch64 · Android 14        ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  ARCHITECTURE:                                                               ║
║  • Self-Organizing Dissipative Agent  (SODA)  ← Prigogine 1977              ║
║  • Butterfly Transform O(N log N)  Multi-Agent Attention                    ║
║  • Sparse Weight Matrix  (70% sparsity, 3× inference speedup)               ║
║  • Manifold Gradient Collision  (Riemannian tangent navigation)              ║
║  • Entropic Homeostasis  +  Lyapunov Stability  per Agent                   ║
║  • Temporal Kalman Belief  (2D enemy position prediction)                   ║
║  • Zero-Copy Ring Buffer Replay  +  Online REINFORCE                        ║
║  • Parallel ML inference via ThreadPoolExecutor  ← v10.1 NEW                ║
║                                                                              ║
║  6 SODA-AI (Alpha→Zeta)  vs  5 BOSS BOTS (ChatGPT/OWEN/Gemini/Deepseek/CLAUDE) ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  DESIGN RATIONALE (inline scientific notes)                                  ║
║  ──────────────────────────────────────────                                  ║
║  [1] SODA  Fokker-Planck discrete update:                                    ║
║      σ_{t+1} = σ_t + α·(H_target - H_t) + β·∇_env + ξ                      ║
║  [2] BUTTERFLY  O(N log N) attention:                                        ║
║      A[i,j] = Σ_k W_k·φ(i,k)·φ(j,k),  k ∈ log₂(N) layers                  ║
║  [3] MANIFOLD  Gram-Schmidt tangent projection:                              ║
║      v_tangent = v_naive - (v_naive·n̂)·n̂                                    ║
║  [4] KALMAN  2D enemy belief:                                                ║
║      x̂_{t|t} = x̂_{t|t-1} + K·(z_t - H·x̂_{t|t-1})                          ║
║  [5] LYAPUNOV  stability monitor:                                            ║
║      V(x)=||x-x*||², dV/dt>0 for 10 steps → stabilization mode              ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  v10.1 improvements over v10.0                                               ║
║  [OPT-1] Parallel ML subprocess via ThreadPoolExecutor(max_workers=6)        ║
║  [OPT-2] AI timeout 2.0s → 0.5s (prevents per-step frame stall)             ║
║  [OPT-3] Single sc.erase()+refresh() per frame                              ║
║  [OPT-4] Manifold field updated only every 3 steps (was every step)         ║
║  [OPT-5] FULLY SELF-CONTAINED — zero imports from config/engine             ║
║          (prevents terminal state conflict with battle71.py)                 ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  v11 (Claude): viết lại 6 boss · sửa luật đâm đầu · sửa loang tô/A* hỏng    ║
║  · mồi bẫy chạy thật · sửa vật lý đuôi khi ăn · rắn mất nước đi không còn   ║
║  biến mất · MAX_STEPS chống trận vô tận · chế độ --headless ghi CSV          ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Usage:                                                                      ║
║    python3 battle10.py                                                       ║
║  Controls:  [+/-] speed  [p] pause  [m] manifold  [r] restart  [q] quit    ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# ── stdlib only — ZERO external project imports ───────────────────────────────
import curses, random, time, subprocess, os, threading, glob, re, math
import struct, json, signal, sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from heapq import heappush, heappop

# [DQN-SWITCH v2] ctypes bridge — không subprocess, không Python encoder.
# libvd5.so được nạp 1 lần khi import; schema_hash kiểm tra tự động.
# Encoder 15 chiều nằm hoàn toàn trong C++ (vd5_encode_one) — không còn
# bản Python song song → không còn rủi ro lệch im lặng.
from dqn_agent import (VD5Handle, build_board_bytes, build_head_bytes,
                        ACTION_IDX_TO_CHAR, VD5LibError,
                        STATE_DIM as _DQN_STATE_DIM)

# ══════════════════════════════════════════════════════════════════
#  CONSTANTS  (self-contained, independent of config.py)
# ══════════════════════════════════════════════════════════════════
BOARD   = 20
ACTIONS = ['U', 'D', 'L', 'R']
MOVES   = {'U': (-1, 0), 'D': (1, 0), 'L': (0, -1), 'R': (0, 1)}

BASE     = os.environ.get('SNAKE_BASE', '/data/data/com.termux/files/home/d/b/snake_ai')
MODELDIR = f'{BASE}/models'
DATADIR  = f'{BASE}/replay'   # separate from battle71's data/
BINARY   = f'{BASE}/vd5_dqn'

N_ML  = 6    # SODA AI agents
N_BOT = 6    # deterministic boss bots (ChatGPT / OWEN / Gemini / Deepseek / CLAUDE / Grok)
N     = 12   # total agents

SABOTAGE_COST     = 8     # điểm trừ mỗi lần kích hoạt sabotage hợp lệ (qua API, không chạm state)
SABOTAGE_COOLDOWN = 15    # step tối thiểu giữa 2 lần sabotage cùng 1 bot

MAX_FOODS      = 6
FINETUNE_STEPS = 999
AI_TIMEOUT     = 0.5   # [OPT-2] was 2.0

# ── [DQN-SWITCH] tham số bắt buộc phải khớp với model .bin đã train ─────────
# STATE_DIM=27 và thứ tự chiều PHẢI khớp SnakeStateEncoder trong dqn_agent.py
# (vốn được viết để khớp encode_state() trong vd5_dqn.cpp).
# HIDDEN phải khớp đúng --hidden lúc bạn chạy `vd5_dqn train`. Nếu bạn train
# model với --hidden khác 32, ĐỔI SỐ NÀY, nếu không load() bên C++ sẽ báo lỗi
# "Kích thước layer không khớp model" và infer/finetune sẽ thất bại êm re
# (subprocess trả returncode != 0, agent rơi về SODA fallback).
HIDDEN          = 32
FINETUNE_MIN_TX = 40     # tối thiểu bấy nhiêu transition mới đáng gọi finetune
FINETUNE_MAX_TX = 4000   # rolling window: không cho file transitions phình vô hạn

REWARD_KILL    = 10
REWARD_FOOD    = 1
REWARD_SURVIVE = 50
REWARD_WIN     = 40

NAMES    = ['Alpha', 'Beta', 'Gamma', 'Delta', 'Echo', 'Zeta',
            'ChatGPT', 'OWEN', 'Gemini', 'Deepseek', 'CLAUDE', 'Grok']
SNAKE_CH = ['♦', '♥', '♦', '♥', '★', '●', '▲', '◆', '■', '✚', '✦', '⬡']
FOOD_CH  = ['∆', '★']

STARTS = [
    [(1,  1),  (1,  2),  (1,  3)],    # Alpha
    [(1,  17), (1,  16), (1,  15)],   # Beta
    [(10, 1),  (10, 2),  (10, 3)],    # Gamma
    [(10, 17), (10, 16), (10, 15)],   # Delta
    [(18, 1),  (18, 2),  (18, 3)],    # Echo
    [(18, 17), (18, 16), (18, 15)],   # Zeta
    [(1,  9),  (1,  10), (1,  11)],   # ChatGPT
    [(18, 9),  (18, 10), (18, 11)],   # OWEN
    [(5,  9),  (5,  10), (5,  11)],   # Gemini
    [(10, 9),  (10, 10), (10, 11)],   # Deepseek
    [(14, 9),  (14, 10), (14, 11)],   # CLAUDE
    [(4,  4),  (4,  5),  (4,  6)],    # Grok
]


# ══════════════════════════════════════════════════════════════════
#  [1] BUTTERFLY TRANSFORM  O(N log N)
# ══════════════════════════════════════════════════════════════════
class ButterflyAttention:
    """
    Multi-Agent Attention with O(N log N) complexity.

    Architecture:
      Layer k: exchange information between agent pairs with stride 2^k.
      Each layer uses a shared sparse weight matrix W ∈ R^{D×D}.
      Total ops: O(N log N) vs full O(N²) attention.
    """

    def __init__(self, n_agents: int = 10, feat_dim: int = 8) -> None:
        self.N        = n_agents
        self.D        = feat_dim
        self.n_layers = max(1, int(math.ceil(math.log2(n_agents))))
        self._init_sparse_weights()

    def _init_sparse_weights(self) -> None:
        self.W = []
        for _ in range(self.n_layers):
            w = [[random.gauss(0, 0.1) for _ in range(self.D)]
                 for _ in range(self.D)]
            self.W.append(self._sparsify(w))

    def _sparsify(self, matrix, keep_ratio: float = 0.3) -> dict:
        flat = [(abs(matrix[i][j]), i, j)
                for i in range(self.D) for j in range(self.D)]
        flat.sort(reverse=True)
        threshold = max(1, int(len(flat) * keep_ratio))
        return {(i, j): matrix[i][j] for _, i, j in flat[:threshold]}

    def _sparse_matvec(self, sparse_W: dict, v: list) -> list:
        result = [0.0] * self.D
        for (i, j), w in sparse_W.items():
            result[i] += w * v[j]
        return result

    @staticmethod
    def _sigmoid(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))

    def _butterfly_layer(self, features: list, layer_idx: int) -> list:
        stride = 1 << layer_idx
        out = [f[:] for f in features]
        for i in range(0, self.N, stride * 2):
            for k in range(min(stride, self.N - i)):
                bi = i + k + stride
                if bi >= self.N:
                    continue
                ai = i + k
                fa = self._sparse_matvec(self.W[layer_idx], features[ai])
                fb = self._sparse_matvec(self.W[layer_idx], features[bi])
                gate = self._sigmoid(sum(fa[d] * fb[d] for d in range(self.D)))
                for d in range(self.D):
                    out[ai][d] = features[ai][d] + gate * fb[d] * 0.1
                    out[bi][d] = features[bi][d] + (1 - gate) * fa[d] * 0.1
        return out

    def compute_attention(self, features: list) -> list:
        out = [f[:] for f in features]
        for layer in range(self.n_layers):
            out = self._butterfly_layer(out, layer)
        return out

    def update_weights(self, grad_signal: float) -> None:
        lr = 0.001
        for layer in range(self.n_layers):
            self.W[layer] = {
                k: w + lr * grad_signal * random.gauss(0, 0.001)
                for k, w in self.W[layer].items()
            }


_butterfly = ButterflyAttention(n_agents=N, feat_dim=8)


# ══════════════════════════════════════════════════════════════════
#  [2] SELF-ORGANIZING DISSIPATIVE AGENT  (SODA)
# ══════════════════════════════════════════════════════════════════
class SODAAgent:
    """
    Self-Organizing Dissipative Agent.

    Internal state variables:
      σ  (entropy)   — policy stochasticity  ∈ (0,1)
      ρ  (energy)    — internal energy budget
      φ  (curiosity) — exploration drive
      V  (lyapunov)  — stability monitor

    Update (Fokker-Planck discrete):
      σ_{t+1} = σ_t + α(H_target - H_t) + β∇_env + ξ
    """

    def __init__(self, idx: int) -> None:
        self.idx      = idx
        self.sigma    = 0.5
        self.H_target = 0.5
        self.alpha    = 0.05
        self.beta     = 0.02
        self.rho      = 1.0
        self.phi      = 0.3
        self.phi_decay= 0.98
        self.visited: set = set()
        self.lyapunov_V   = 0.0
        self.lyapunov_history: deque = deque(maxlen=10)
        self.stabilization_mode = False
        self.kalman: dict = {}
        self.feature = [0.0] * 8
        self.reinforce_buf: deque = deque(maxlen=50)
        self.baseline = 0.0

    def update_entropy(self, n_safe: int, env_grad: float) -> None:
        H_t   = min(1.0, n_safe / 4.0)
        delta = self.alpha * (self.H_target - H_t) + self.beta * env_grad
        noise = random.gauss(0, 0.005)
        self.sigma = max(0.01, min(0.99, self.sigma + delta + noise))

    def update_lyapunov(self, pos) -> None:
        if pos:
            r, c = pos
            V_new = (r - BOARD / 2) ** 2 + (c - BOARD / 2) ** 2
            self.lyapunov_history.append(V_new)
            self.lyapunov_V = V_new
            if len(self.lyapunov_history) >= 10:
                dV = self.lyapunov_history[-1] - self.lyapunov_history[0]
                self.stabilization_mode = dV > 50

    def update_curiosity(self, pos) -> None:
        if pos:
            novelty = 0.0 if pos in self.visited else 1.0
            self.visited.add(pos)
            self.phi = self.phi * self.phi_decay + novelty * (1 - self.phi_decay)
            if len(self.visited) > 500:
                self.visited = set(list(self.visited)[-300:])

    def update_kalman(self, enemy_idx: int, observed_pos: tuple) -> tuple:
        if enemy_idx not in self.kalman:
            self.kalman[enemy_idx] = {
                'x': float(observed_pos[0]), 'y': float(observed_pos[1]),
                'vx': 0.0, 'vy': 0.0, 'P': 1.0,
            }
            return observed_pos
        s  = self.kalman[enemy_idx]
        s['x'] += s['vx']; s['y'] += s['vy']; s['P'] += 0.1
        K       = s['P'] / (s['P'] + 0.5)
        s['vx'] = s['vx'] * 0.8 + K * (observed_pos[0] - s['x']) * 0.2
        s['vy'] = s['vy'] * 0.8 + K * (observed_pos[1] - s['y']) * 0.2
        s['x'] += K * (observed_pos[0] - s['x'])
        s['y'] += K * (observed_pos[1] - s['y'])
        s['P']  = (1 - K) * s['P']
        return (int(round(s['x'])), int(round(s['y'])))

    def encode_feature(self, snake: list, foods: list, others: list) -> None:
        if not snake:
            self.feature = [0.0] * 8
            return
        hd   = snake[0]
        food = _nearest_food(hd, foods)
        dr   = (food[0] - hd[0]) / BOARD
        dc   = (food[1] - hd[1]) / BOARD
        blocked: set = set(snake[1:])
        for o in others:
            blocked.update(o)
        danger = sum(
            1 for (r, c) in [(-1, 0), (1, 0), (0, -1), (0, 1)]
            if not (0 <= hd[0]+r < BOARD and 0 <= hd[1]+c < BOARD)
            or (hd[0]+r, hd[1]+c) in blocked
        )
        self.feature = [
            dr, dc,
            danger / 4.0,
            len(snake) / BOARD,
            self.sigma,
            self.phi,
            self.lyapunov_V / (BOARD ** 2),
            1.0 if self.stabilization_mode else 0.0,
        ]

    def record_transition(self, feat: list, action: str, reward: float) -> None:
        self.reinforce_buf.append((feat[:], action, reward))

    def compute_policy_gradient(self) -> float:
        if len(self.reinforce_buf) < 5:
            return 0.0
        rewards = [r for _, _, r in self.reinforce_buf]
        R_mean  = sum(rewards) / len(rewards)
        self.baseline = 0.9 * self.baseline + 0.1 * R_mean
        return sum(r - self.baseline for r in rewards[-10:]) / 10.0


# ══════════════════════════════════════════════════════════════════
#  [3] MANIFOLD GRADIENT COLLISION
# ══════════════════════════════════════════════════════════════════
class ManifoldCollision:
    """
    Riemannian manifold representation of collision space.
    Tangent projection: v_tangent = v - (v·n̂)·n̂
    where n̂ is the normalized danger gradient at a position.
    """

    def __init__(self) -> None:
        self._field = [[0.0] * BOARD for _ in range(BOARD)]
        self._decay = 0.9

    def update_field(self, snakes: list, _step: int) -> None:
        # Decay
        for r in range(BOARD):
            for c in range(BOARD):
                self._field[r][c] *= self._decay
        # Source at snake bodies
        for snake in snakes:
            if not snake:
                continue
            for r, c in snake:
                self._field[r][c] = min(1.0, self._field[r][c] + 0.8)
                for dr in range(-1, 2):
                    for dc in range(-1, 2):
                        if dr == dc == 0:
                            continue
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < BOARD and 0 <= nc < BOARD:
                            dist = math.sqrt(dr * dr + dc * dc)
                            self._field[nr][nc] = min(
                                1.0, self._field[nr][nc] + 0.3 / dist)

    def manifold_gradient(self, pos: tuple) -> tuple:
        r, c = pos
        if r > 0 and r < BOARD - 1:
            df_dr = (self._field[r+1][c] - self._field[r-1][c]) / 2.0
        elif r == 0:
            df_dr = self._field[r+1][c] - self._field[r][c]
        else:
            df_dr = self._field[r][c] - self._field[r-1][c]
        if c > 0 and c < BOARD - 1:
            df_dc = (self._field[r][c+1] - self._field[r][c-1]) / 2.0
        elif c == 0:
            df_dc = self._field[r][c+1] - self._field[r][c]
        else:
            df_dc = self._field[r][c] - self._field[r][c-1]
        norm = math.sqrt(df_dr * df_dr + df_dc * df_dc) + 1e-8
        return df_dr / norm, df_dc / norm

    def tangent_move_score(self, from_pos: tuple, to_pos: tuple) -> float:
        v_r = to_pos[0] - from_pos[0]
        v_c = to_pos[1] - from_pos[1]
        n_r, n_c   = self.manifold_gradient(from_pos)
        normal_comp = abs(v_r * n_r + v_c * n_c)
        target_danger = self._field[to_pos[0]][to_pos[1]] \
            if 0 <= to_pos[0] < BOARD and 0 <= to_pos[1] < BOARD else 1.0
        return -normal_comp - target_danger * 2.0

    def danger_at(self, pos: tuple) -> float:
        r, c = pos
        if 0 <= r < BOARD and 0 <= c < BOARD:
            return self._field[r][c]
        return 1.0


_manifold = ManifoldCollision()

# SODA instances
_soda_agents = [SODAAgent(i) for i in range(N_ML)]


# ══════════════════════════════════════════════════════════════════
#  MODEL RESOLVER  (auto-picks latest generation)
# ══════════════════════════════════════════════════════════════════
def resolve_models() -> list:
    """
    Auto-resolve the most recent model for each of the 6 ML agents.

    Priority:
      1. gen{N}_{slot}/ directory where slot matches agent index
      2. gen{N}/ directory with agent_{letter}.bin (sorted newest first)
      3. models/agent_{letter}.bin fallback
      4. None (SODA greedy fallback)
    """
    gen_dirs = []
    if os.path.isdir(MODELDIR):
        for d in os.listdir(MODELDIR):
            m = re.match(r'^gen(\d+)(?:_(\d+))?$', d)
            if m and os.path.isdir(os.path.join(MODELDIR, d)):
                gen_dirs.append((
                    int(m.group(1)),
                    int(m.group(2)) if m.group(2) else None,
                    d,
                ))
        gen_dirs.sort(key=lambda x: (x[0], x[1] if x[1] is not None else -1), reverse=True)

    paths = []
    for idx in range(N_ML):
        letter = chr(ord('a') + idx)
        found  = None

        # Pass 1: slotted gen dirs (gen10_0 → agent 0, etc.)
        for gn, slot, dname in gen_dirs:
            if slot == idx:
                bins = glob.glob(os.path.join(MODELDIR, dname, '*.bin'))
                if bins:
                    found = max(bins, key=os.path.getmtime)
                    break

        # Pass 2: unslotted gen dirs (gen01, gen02, …)
        if not found:
            for gn, slot, dname in gen_dirs:
                if slot is None:
                    p = os.path.join(MODELDIR, dname, f'agent_{letter}.bin')
                    if os.path.exists(p):
                        found = p
                        break
                    bins = glob.glob(os.path.join(MODELDIR, dname, '*.bin'))
                    if bins:
                        found = max(bins, key=os.path.getmtime)
                        break

        # Pass 3: flat model dir
        if not found:
            p = os.path.join(MODELDIR, f'agent_{letter}.bin')
            if os.path.exists(p):
                found = p

        paths.append(found)
    return paths


_MODEL_PATHS = None
_DEBUG_LOG: deque = deque(maxlen=12)   # [DEBUG] xem _ask_ml_agent có thực sự dùng model không


def get_model_paths(refresh: bool = False) -> list:
    global _MODEL_PATHS
    if _MODEL_PATHS is None or refresh:
        _MODEL_PATHS = resolve_models()
    return _MODEL_PATHS


# ══════════════════════════════════════════════════════════════════
#  FINE-TUNE ENGINE  (background thread, SODA policy gradient)
# ══════════════════════════════════════════════════════════════════
os.makedirs(DATADIR, exist_ok=True)
_training_status: dict = {}


def _finetune_worker(agent_idx: int, model_path: str, data_path: str) -> None:
    """[DQN-SWITCH] Học tiếp từ transition THẬT (s,a,r,s2,done) của chính ván
    vừa đấu — không phải bắt chước văn bản như charlm cũ. Gọi mode `finetune`
    mới trong vd5_dqn.cpp, ghi đè lại đúng model_path (in-place), nên lần
    infer kế tiếp của agent này tự động dùng trọng số mới — đây chính là
    "cập nhật sự thông minh qua từng trận đấu" bạn muốn."""
    name = NAMES[agent_idx]
    _training_status[agent_idx] = f'⚙ {name} DQN-finetune...'
    try:
        res = subprocess.run(
            [BINARY, 'finetune', model_path, data_path,
             f'--hidden={HIDDEN}', '--epochs=3', '--lr=5e-4',
             f'--out={model_path}'],
            capture_output=True, text=True, timeout=60,
        )
        _training_status[agent_idx] = (
            f'✓ {name} evolved! (DQN finetune)'
            if res.returncode == 0 else f'✗ {name} fail: {res.stderr[:60]}')
    except Exception as e:
        _training_status[agent_idx] = f'✗ {name} err: {e!r}'
    time.sleep(8)
    _training_status.pop(agent_idx, None)


def maybe_schedule_finetune(agent_idx: int, model_path) -> None:
    """[DQN-SWITCH] Gọi khi đã tích luỹ đủ transition thật cho agent này.
    Thay thế hoàn toàn schedule_finetune() cũ (dựa trên prompt/outcome text)."""
    if not model_path or not os.path.exists(model_path):
        return
    if _tx_counts[agent_idx] < FINETUNE_MIN_TX:
        return
    data_path = os.path.join(DATADIR, f'agent_{agent_idx}_transitions.csv')
    if not os.path.exists(data_path):
        return
    _tx_counts[agent_idx] = 0  # reset đếm, không finetune lặp trên cùng dữ liệu ngay lập tức
    threading.Thread(
        target=_finetune_worker,
        args=(agent_idx, model_path, data_path),
        daemon=True,
    ).start()


# ══════════════════════════════════════════════════════════════════
#  GAME ENGINE  (standalone, independent of engine.py)
# ══════════════════════════════════════════════════════════════════
def _safe_moves_local(snake: list, others: list) -> list:
    """Local safe_moves — does NOT conflict with engine.py.

    [FIX] Trước đây blocked = set(snake[1:]) coi CẢ đốt đuôi là vật cản.
    Nhưng game_step_local() (bộ máy vật lý thật) chỉ tính self-collision
    với snake[1:-1] (bỏ qua đuôi — vì đuôi sẽ dời đi ở bước kế tiếp, trừ khi
    ăn mồi). vd5_dqn.cpp và dqn_agent.py cũng dùng ignore_tail=True. Sự lệch
    này khiến safety-gate ở đây khắt khe hơn thực tế cần thiết: nó từ chối
    oan cả những nước đi hợp lệ của model (đi vào ô đuôi), buộc rơi vào
    fallback SODA heuristic (chưa được luyện) thay vì dùng đúng quyết định
    của DQN — nhìn giống "model chơi ngu" nhưng thực ra là bị chặn oan.
    Đốt đuôi CHỈ được bỏ qua nếu rắn KHÔNG vừa ăn mồi ở bước trước (nếu vừa
    ăn, đuôi không dời đi — nhưng vì ta không biết trước liệu nước đi này
    có ăn mồi hay không, dùng ignore_tail là xấp xỉ chuẩn, khớp với cách
    C++/encoder đang làm — xem comment tương ứng trong vd5_dqn.cpp).
    """
    hd      = snake[0]
    blocked: set = set(snake[1:-1]) if len(snake) > 1 else set()
    for o in others:
        blocked.update(o)
    result = []
    for a, (dr, dc) in zip(ACTIONS, [(-1, 0), (1, 0), (0, -1), (0, 1)]):
        nr, nc = hd[0] + dr, hd[1] + dc
        if 0 <= nr < BOARD and 0 <= nc < BOARD and (nr, nc) not in blocked:
            result.append(a)
    return result


def _flood_fill(start: tuple, blocked: set) -> int:
    if start in blocked:
        return 0
    vis: set = {start}
    q = deque([start])
    while q:
        r, c = q.popleft()
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if (0 <= nr < BOARD and 0 <= nc < BOARD
                    and (nr, nc) not in blocked and (nr, nc) not in vis):
                vis.add((nr, nc))
                q.append((nr, nc))
    return len(vis)


def _survival_candidates(snake: list, others: list, safe: list,
                          all_blocked: set) -> list:
    """[ANTI-CORNER] Lọc safe-moves (chỉ mới an toàn 1-bước, không đâm
    tường/thân NGAY LẬP TỨC) xuống các nước dẫn tới vùng trống đủ chỗ chứa
    toàn thân rắn (flood-fill >= chiều dài rắn). Đây chính là lỗ hổng khiến
    SODA-AI hay 'tự đi vào góc chết' dù từng bước đều hợp lệ — 1-step safety
    không thấy được việc con rắn đang tự bịt đường lui vào một túi cụt nhỏ
    dần. Cùng kỹ thuật bot_claude/bot_owen/bot_gemini đã dùng (và nhờ đó ít
    khi tự chết), áp dụng thống nhất cho cả DQN infer lẫn SODA fallback.
    Nếu bị vây tứ phía (không nước nào đủ rộng), trả về nước rộng nhất còn
    lại thay vì đứng yên chịu chết (hallucination guard)."""
    if len(safe) <= 1:
        return safe
    my_len = len(snake)
    tail   = snake[-1]
    scored = []
    for a in safe:
        dr, dc = MOVES[a]
        nxt = (snake[0][0] + dr, snake[0][1] + dc)
        space = _flood_fill(nxt, all_blocked - {tail})
        scored.append((space, a))
    spacious = [a for space, a in scored if space >= my_len]
    return spacious if spacious else [max(scored)[1]]


def _astar_first(start: tuple, goal: tuple, blocked: set):
    if start == goal:
        return None
    heap = [(0, start, None)]
    g    = {start: 0}
    while heap:
        f, cur, fa = heappop(heap)
        if cur == goal:
            return fa
        for act, (dr, dc) in zip(ACTIONS, [(-1, 0), (1, 0), (0, -1), (0, 1)]):
            nxt = (cur[0] + dr, cur[1] + dc)
            if not (0 <= nxt[0] < BOARD and 0 <= nxt[1] < BOARD) or nxt in blocked:
                continue
            ng = g[cur] + 1
            if nxt not in g or ng < g[nxt]:
                g[nxt] = ng
                h = ng + abs(nxt[0] - goal[0]) + abs(nxt[1] - goal[1])
                heappush(heap, (h, nxt, fa or act))
    return None


def _nearest_food(hd: tuple, foods: list) -> tuple:
    if not foods:
        return (BOARD // 2, BOARD // 2)
    return min(foods, key=lambda f: abs(hd[0] - f[0]) + abs(hd[1] - f[1]))


def _spawn_food(snakes: list, existing: list):
    occ: set = set(existing)
    for s in snakes:
        if s:
            occ.update(s)
    free = [(r, c) for r in range(BOARD) for c in range(BOARD)
            if (r, c) not in occ]
    return random.choice(free) if free else None


def game_step_local(snakes: list, actions: list, foods: list):
    """
    Physics step. Returns (new_snakes, new_foods, events).
    Event shapes: ('wall',i), ('self',i), ('kill',killer,victim), ('eat',i,len)
    """
    new_heads = {}
    for i in range(N):
        if snakes[i] and actions[i]:
            dr, dc       = MOVES[actions[i]]
            new_heads[i] = (snakes[i][0][0] + dr, snakes[i][0][1] + dc)

    ns   = [None] * N
    evs  = []
    dead: set = set()
    corpse_cells = []
    # [FIX v11] rắn ăn mồi ở bước này thì đuôi đứng yên → đuôi vẫn chặn đường
    _food_set = set(foods)
    eats = {i for i, h in new_heads.items() if h in _food_set}

    # Wall + self collision
    for i in range(N):
        if i not in new_heads:
            continue
        hd = new_heads[i]
        if not (0 <= hd[0] < BOARD and 0 <= hd[1] < BOARD):
            dead.add(i); evs.append(('wall', i))
            corpse_cells.append(snakes[i][0])
            continue
        own_body = snakes[i][1:] if i in eats else snakes[i][1:-1]
        if hd in set(own_body):
            dead.add(i); evs.append(('self', i))
            corpse_cells.append(snakes[i][0])

    # Body collision with other snakes
    for i in range(N):
        if i in dead or i not in new_heads:
            continue
        hd = new_heads[i]
        for j in range(N):
            if j == i or not snakes[j]:
                continue
            j_body = (set(snakes[j][:-1]) if (j in new_heads and j not in eats)
                      else set(snakes[j]))
            if hd in j_body:
                dead.add(i); evs.append(('kill', j, i))
                corpse_cells.append(snakes[i][0])
                break

    # Head-on collision
    alive_moving = [i for i in range(N) if i not in dead and i in new_heads]
    for ia_idx in range(len(alive_moving)):
        for ib_idx in range(ia_idx + 1, len(alive_moving)):
            ia, ib = alive_moving[ia_idx], alive_moving[ib_idx]
            if ia in dead or ib in dead:
                continue
            if new_heads[ia] == new_heads[ib]:
                dead.add(ia); evs.append(('kill', ib, ia))
                corpse_cells.append(snakes[ia][0])
                dead.add(ib); evs.append(('kill', ia, ib))
                corpse_cells.append(snakes[ib][0])

    # Advance surviving snakes
    eaten: set = set()
    for i in range(N):
        if i in dead:
            ns[i] = None
            continue
        if i not in new_heads:
            ns[i] = None
            continue
        hd   = new_heads[i]
        body = [hd] + snakes[i][:]
        if hd in set(foods):
            eaten.add(hd)
            evs.append(('eat', i, len(body)))
        else:
            body = body[:-1]
        ns[i] = body

    # Update food
    new_foods = [f for f in foods if f not in eaten]
    occ: set  = set(new_foods)
    for s in ns:
        if s:
            occ.update(s)
    for cell in corpse_cells:
        if cell not in occ and len(new_foods) < MAX_FOODS:
            new_foods.append(cell)
            occ.add(cell)
    while len(new_foods) < MAX_FOODS:
        f = _spawn_food(ns, new_foods)
        if f:
            new_foods.append(f)
        else:
            break

    return ns, new_foods, evs


def reset_game():
    snakes = [list(s) for s in STARTS]
    foods  = []
    while len(foods) < MAX_FOODS:
        f = _spawn_food(snakes, foods)
        if f:
            foods.append(f)
        else:
            break
    return snakes, foods


# ══════════════════════════════════════════════════════════════════
#  BOSS BOTS  (ChatGPT / OWEN / Gemini / Deepseek / CLAUDE)
# ══════════════════════════════════════════════════════════════════
def _manifold_safe_score(snake: list, others: list, move: str) -> float:
    hd = snake[0]
    dr, dc = MOVES[move]
    nxt     = (hd[0] + dr, hd[1] + dc)
    blocked: set = set(snake[1:])
    for o in others:
        blocked.update(o[:-1])
    return _flood_fill(nxt, blocked) + _manifold.tangent_move_score(hd, nxt) * 3.0


def _survival_gate(snake, others):
    """[SURVIVAL_GATE] Bắt buộc cho MỌI bot — chạy đầu tiên, luôn luôn.
    Trả về danh sách nước đi không tự sát ngay lập tức. Đây là ranh giới
    cứng: không sabotage nào được phép kích hoạt trước khi bước này chạy."""
    return _safe_moves_local(list(snake), [list(o) for o in others])


def _fallback_move(snake, others):
    """Khi SURVIVAL_GATE rỗng (bị vây tứ phía) — chọn nước đi ít tệ nhất
    thay vì trả về hướng cố định mù quáng (lỗi từng thấy ở nhiều bot cũ)."""
    safe = _survival_gate(snake, others)
    if safe:
        return max(safe, key=lambda a: _manifold_safe_score(
            list(snake), [list(o) for o in others], a))
    for a, (dr, dc) in zip(ACTIONS, [(-1, 0), (1, 0), (0, -1), (0, 1)]):
        nr, nc = snake[0][0] + dr, snake[0][1] + dc
        if 0 <= nr < BOARD and 0 <= nc < BOARD:
            return a
    return ACTIONS[0]


def _blocked_set(snake, others):
    b = set(snake[1:])
    for o in others:
        if o:
            b.update(o[:-1] if len(o) > 1 else o)
    return b


def _act_delta(hd, act):
    dr, dc = MOVES[act]
    return (hd[0] + dr, hd[1] + dc)


# ══════════════════════════════════════════════════════════════════
#  BOSS BOTS v11  (ChatGPT / OWEN / Gemini / Deepseek / CLAUDE / Grok)
#
#  Viết lại toàn bộ. Các lỗi của bản cũ đã sửa:
#   [B1] Đâm đầu: vật lý giết CẢ HAI bất kể dài ngắn → bản cũ thưởng lớn
#        cho việc kề đầu "con ngắn hơn" = tự sát đổi mạng. Nay: mọi ô kề
#        đầu địch (bất kể dài ngắn) đều là vùng nguy hiểm.
#   [B2] _flood_fill(đầu_địch, blocked) luôn = 0 vì đầu nằm trong blocked
#        → mọi phép "địch sắp hết chỗ" luôn đúng, vô nghĩa. Nay dùng
#        Voronoi đa nguồn: mỗi rắn được tính vùng nó tới trước.
#   [B3] A* tới đầu địch luôn trả None (đích bị chặn) → bỏ, thay bằng
#        tìm kiếm trước nhiều nước + Voronoi.
#   [B4] zone_denial / false_signal / taunt không có tác dụng vật lý mà
#        vẫn trừ điểm → bỏ. Chỉ giữ mồi bẫy (decoy_food) có thật.
#
#  Lõi chung (mọi bot đều có):
#   • Loang tô theo thời gian: ô thân rắn được coi là trống đúng lúc
#     đốt đuôi dời đi (không quá khắt khe, không quá liều).
#   • Kiểm tra đủ chỗ chứa thân + với tới được đuôi (phao cứu sinh).
#   • Voronoi đa nguồn: chiếm lãnh thổ, giành mồi mình tới trước.
#   • Phát hiện địch bị nhốt (vùng < thân) → dồn chết.
#   • Tránh mọi ô kề đầu địch (đâm đầu = cả hai chết).
#   • Tìm kiếm trước nhiều nước, có giới hạn thời gian.
#  Mỗi bot một phong cách (bộ trọng số) để RL học nhiều kiểu đối thủ.
# ══════════════════════════════════════════════════════════════════
_NCELL = BOARD * BOARD
_NB: list = []    # _NB[ô]  = [(hành_động, ô_kề), ...]
_NBC: list = []   # _NBC[ô] = [ô_kề, ...]
for _cidx in range(_NCELL):
    _rr, _cc = divmod(_cidx, BOARD)
    _lst = []
    for _a, (_dr, _dc) in zip(ACTIONS, [(-1, 0), (1, 0), (0, -1), (0, 1)]):
        _nr, _nc = _rr + _dr, _cc + _dc
        if 0 <= _nr < BOARD and 0 <= _nc < BOARD:
            _lst.append((_a, _nr * BOARD + _nc))
    _NB.append(_lst)
    _NBC.append([_x for _, _x in _lst])

CLAUDE_LEVEL    = 100      # núm độ khó boss CLAUDE: 0 (dễ) → 100 (tối đa)
BOT_TIME_BUDGET = 0.025    # giây suy nghĩ tối đa / nước cho boss CLAUDE
MAX_DECOY       = 2        # số mồi bẫy được phép vượt MAX_FOODS
MAX_STEPS       = 3000     # chống trận vô tận (2 con cùng đuổi đuôi)

_BOT_VIEW_IDS: list = []   # chỉ số agent tương ứng từng phần tử 'others'
_BOT_TIME: dict = {}       # {tên_bot: [tổng_giây, số_lần]}
_BOT_CALLS: dict = {}      # bộ đếm lượt gọi (để chạy mồi bẫy thưa ra)
_SODA_DEATHS = {'wall': 0, 'self': 0, 'body': 0}
_DEATH_FILE = os.path.join(DATADIR, 'soda_deaths.json')
try:
    with open(_DEATH_FILE) as _f:
        _SODA_DEATHS.update({k: int(v) for k, v in json.load(_f).items()
                             if k in _SODA_DEATHS})
except Exception:
    pass


def _record_soda_death(kind: str) -> None:
    """Ghi kiểu chết của SODA để boss CLAUDE khai thác điểm yếu."""
    if kind in _SODA_DEATHS:
        _SODA_DEATHS[kind] += 1


def _save_soda_deaths() -> None:
    try:
        with open(_DEATH_FILE, 'w') as f:
            json.dump(_SODA_DEATHS, f)
    except Exception:
        pass


def _bot_ctx(snake, foods, others) -> dict:
    """Chuyển bàn cờ sang chỉ số ô (r*BOARD+c) + bảng 'thời điểm ô trống'."""
    B = BOARD
    me = [r * B + c for r, c in snake]
    fset = {r * B + c for r, c in foods}
    ids = (list(_BOT_VIEW_IDS) if len(_BOT_VIEW_IDS) == len(others)
           else [-1] * len(others))
    base = [0] * _NCELL
    eh, el, eid, eb = [], [], [], []
    danger: set = set()
    for k, o in enumerate(others):
        if not o:
            continue
        body = [r * B + c for r, c in o]
        L = len(body)
        for i, cell in enumerate(body):
            t = L - i                         # đốt thứ i trống sau L-i bước
            if t > base[cell]:
                base[cell] = t
        h = body[0]
        if any(n in fset for n in _NBC[h]):   # có thể ăn → đuôi đứng yên 1 bước
            if base[body[-1]] < 2:
                base[body[-1]] = 2
        eh.append(h); el.append(L); eid.append(ids[k]); eb.append(body)
        danger.update(_NBC[h])                # [B1] đâm đầu = cả hai chết
    # Bảng bảo thủ: thân địch là tường vĩnh viễn (trừ đuôi sắp dời), ô kề
    # đầu địch cũng là tường (địch có thể bò vào bịt). Thân ta tính theo thời gian.
    hbase = [999 if b > 1 else 0 for b in base]
    for c in danger:
        hbase[c] = 999
    return {'me': me, 'foods': fset, 'base': base, 'hbase': hbase, 'eh': eh,
            'el': el, 'eid': eid, 'eb': eb, 'danger': danger}


def _legal(v: int, body: list, t: int, ctx: dict) -> bool:
    """Ô v có đi vào được ở bước thứ t (tính từ hiện tại) không."""
    if ctx['base'][v] > t:
        return False
    if v in ctx['foods']:                     # ăn → đuôi mình đứng yên
        return v not in body
    return v not in body or v == body[-1]


def _eval(body: list, ate: bool, ctx: dict, W: dict) -> float:
    """Chấm điểm thế cờ sau khi rắn của ta đã ở vị trí 'body'."""
    B = BOARD
    L = len(body)
    fa = ctx['base'][:]
    for i, cell in enumerate(body):
        t = L - i
        if t > fa[cell]:
            fa[cell] = t
    head = body[0]

    # ── 1. Loang tô theo thời gian: không gian sống + với tới đuôi ──
    cap = 2 * L + 40
    vis = bytearray(_NCELL)
    vis[head] = 1
    cur = [head]
    cnt, d = 1, 0
    while cur and cnt < cap:
        d += 1
        nxt = []
        for u in cur:
            for v in _NBC[u]:
                if not vis[v] and fa[v] <= d:
                    vis[v] = 1
                    nxt.append(v)
                    cnt += 1
        cur = nxt
    tail_ok = cnt >= cap or bool(vis[body[-1]])

    # ── 1b. Loang tô bảo thủ (phao cứu sinh): địch còn bò tới bịt túi nên
    #        bản trên quá lạc quan. Thân địch + ô kề đầu địch = tường; thân
    #        ta trống dần theo thời gian. Với tới đuôi mình = sống vô hạn. ──
    fh = ctx['hbase'][:]
    for i, cell in enumerate(body):
        fh[cell] = L - i
    scap = 2 * L + 30
    svis = bytearray(_NCELL)
    svis[head] = 1
    cur = [head]
    scnt, d = 1, 0
    stail = False
    tail = body[-1]
    while cur and scnt < scap:
        d += 1
        nxt = []
        for u in cur:
            for v in _NBC[u]:
                if not svis[v] and fh[v] <= d:
                    svis[v] = 1
                    nxt.append(v)
                    scnt += 1
                    if v == tail:
                        stail = True
        cur = nxt
    stail = stail or scnt >= scap
    tight = scnt < L and not stail

    # ── 2. Voronoi đa nguồn: ai tới ô nào trước (hoà = không ai) ──
    eh = ctx['eh']
    ne = len(eh)
    own = bytearray(_NCELL)
    own[head] = 1
    front = [(head, 1)]
    for k, h in enumerate(eh):
        if own[h] == 0:
            own[h] = 2 + k
            front.append((h, 2 + k))
    terr = [0] * (ne + 1)
    foods = ctx['foods']
    my_food = 0 if ate else -1
    d = 0
    while front:
        d += 1
        claim: dict = {}
        for u, o in front:
            for v in _NBC[u]:
                if own[v] or fa[v] > d:
                    continue
                p = claim.get(v)
                if p is None:
                    claim[v] = o
                elif p != o:
                    claim[v] = 255
        front = []
        for v, o in claim.items():
            own[v] = o
            if o != 255:
                terr[o - 1] += 1
                front.append((v, o))
                if o == 1 and my_food < 0 and v in foods:
                    my_food = d

    # ── 3. Tổng hợp điểm ──
    s = 0.0
    if cnt < L and not tail_ok:               # tự nhốt mình → gần như chết
        s -= 50000.0 - cnt * 100.0
    if tight:                                 # túi hiện tại không chứa nổi thân
        s -= W['tight'] * (L - scnt + 5)
    s += W['space'] * scnt                  # không gian chắc chắn (bảo thủ)
    s += W['tail'] * ((1.0 if tail_ok else 0.0) + (1.0 if stail else 0.0))
    s += W['terr'] * terr[0]
    el = ctx['el']
    longest = max(el) if el else 0
    hunger = W['food'] * (2.0 if L <= longest + 1 else 1.0)
    if my_food >= 0:
        s += hunger * (30 - min(my_food, 30))
    if ate:
        s += hunger * 5
    eid = ctx['eid']
    hr, hc = divmod(head, B)
    for k in range(ne):
        et = terr[1 + k]
        mult = W['soda_bonus'] if 0 <= eid[k] < N_ML else 1.0
        if et < el[k]:                        # địch bị nhốt trong vùng nhỏ hơn thân
            s += W['trap'] * mult * (1.0 + (el[k] - et) / el[k])
        er, ec = divmod(eh[k], B)
        dk = abs(hr - er) + abs(hc - ec)
        if dk <= 8:                           # ép không gian địch gần ta
            s -= W['squeeze'] * mult * et / 40.0
        if dk <= 2:                           # sát đầu địch → dễ bị ép đâm đầu
            s -= W['near'] * (3 - dk)
    s += W['len'] * L
    return s


def _step_body(body: list, v: int, foods: set):
    ate = v in foods
    return ([v] + body if ate else [v] + body[:-1]), ate


def _search(body: list, depth: int, t: int, ctx: dict, W: dict,
            deadline: float) -> float:
    """Tìm kiếm trước (chỉ nước của ta; địch mô hình hoá bằng bảng thời gian)."""
    best = -1e9
    for _a, v in _NB[body[0]]:
        if not _legal(v, body, t, ctx):
            continue
        nb, ate = _step_body(body, v, ctx['foods'])
        val = _eval(nb, ate, ctx, W)
        if depth > 1 and val > -40000 and time.perf_counter() < deadline:
            val = 0.35 * val + 0.65 * _search(nb, depth - 1, t + 1, ctx, W, deadline)
        if val > best:
            best = val
    return best if best > -1e9 else -90000.0  # không còn nước nào = chết


def _think(snake, foods, others, W: dict, depth: int = 1,
           budget: float = 0.01, blunder: float = 0.0):
    """Trả về (nước_đi, ctx). Lặp sâu dần tới khi hết giờ."""
    t0 = time.perf_counter()
    ctx = _bot_ctx(snake, foods, others)
    body = ctx['me']
    roots = [(a, v) for a, v in _NB[body[0]] if _legal(v, body, 1, ctx)]
    if not roots:
        return _fallback_move(snake, others), ctx
    calm = [(a, v) for a, v in roots if v not in ctx['danger']]
    use = calm or roots
    if blunder > 0 and random.random() < blunder:   # chủ động chơi kém (núm độ khó)
        return random.choice(use)[0], ctx
    deadline = t0 + budget
    best_a = use[0][0]
    for dep in range(1, max(1, depth) + 1):
        scores = {}
        for a, v in use:
            if dep > 1 and time.perf_counter() > deadline:
                scores = None
                break
            nb, ate = _step_body(body, v, ctx['foods'])
            val = _eval(nb, ate, ctx, W)
            if v in ctx['danger']:
                val -= W['danger']
            if dep > 1 and val > -40000:
                val = 0.35 * val + 0.65 * _search(nb, dep - 1, 2, ctx, W, deadline)
            scores[a] = val
        if not scores:
            break
        best_a = max(scores, key=scores.get)
        if time.perf_counter() > deadline:
            break
    return best_a, ctx


def _lure(ctx: dict, my_move: str, soda_only: bool = False):
    """Tìm ô trống nằm trong túi cụt nhỏ hơn thân địch, ngay gần đầu địch
    → đặt mồi bẫy ở đó. Địch lao vào ăn là tự nhốt mình."""
    B = BOARD
    occ = bytearray(_NCELL)
    for b in ctx['eb']:
        for cell in b:
            occ[cell] = 1
    for cell in ctx['me']:
        occ[cell] = 1
    hd = ctx['me'][0]
    dr, dc = MOVES[my_move]
    nr, nc = hd // B + dr, hd % B + dc
    if 0 <= nr < B and 0 <= nc < B:
        occ[nr * B + nc] = 1
    hr0, hc0 = divmod(hd, B)
    order = sorted(range(len(ctx['eh'])),
                   key=lambda k: (0 if 0 <= ctx['eid'][k] < N_ML else 1,
                                  abs(ctx['eh'][k] // B - hr0) + abs(ctx['eh'][k] % B - hc0)))
    for k in order[:3]:
        if soda_only and not (0 <= ctx['eid'][k] < N_ML):
            continue
        h, L = ctx['eh'][k], ctx['el'][k]
        hr, hc = divmod(h, B)
        cands = []
        for ddr in range(-4, 5):
            for ddc in range(-4, 5):
                md = abs(ddr) + abs(ddc)
                if 2 <= md <= 4:
                    r, c = hr + ddr, hc + ddc
                    if 0 <= r < B and 0 <= c < B:
                        cell = r * B + c
                        if not occ[cell] and cell not in ctx['foods']:
                            cands.append(cell)
        random.shuffle(cands)
        for cell in cands[:10]:
            vis = bytearray(_NCELL)
            vis[cell] = 1
            cur = [cell]
            cnt = 1
            while cur and cnt <= L:
                nxt = []
                for u in cur:
                    for v in _NBC[u]:
                        if not vis[v] and not occ[v]:
                            vis[v] = 1
                            nxt.append(v)
                            cnt += 1
                cur = nxt
            if cnt <= L:                       # túi cụt không chứa nổi thân địch
                return divmod(cell, B)
    return None


def _w(**kw) -> dict:
    d = dict(space=2.0, tail=40.0, terr=1.5, food=3.0, trap=60.0,
             squeeze=6.0, len=4.0, danger=400.0, tight=250.0, near=0.0,
             soda_bonus=1.0)
    d.update(kw)
    return d


W_CHATGPT  = _w(food=6.0, terr=1.0, trap=30.0)                   # kẻ săn mồi
W_OWEN     = _w(terr=3.5, squeeze=10.0)                          # kẻ chiếm đất
W_GEMINI   = _w(trap=140.0, squeeze=14.0, food=2.5)              # kẻ dồn góc
W_DEEPSEEK = _w()                                                # nhà tiên tri
W_GROK     = _w(food=5.0, trap=90.0, space=1.5, tail=25.0, tight=120.0)       # kẻ liều
W_CLAUDE   = _w(terr=3.0, squeeze=8.0, trap=100.0, near=150.0,
                space=3.0, tight=400.0, soda_bonus=1.5)          # boss: sống dai + sát thủ


def _tick(name: str) -> int:
    _BOT_CALLS[name] = _BOT_CALLS.get(name, 0) + 1
    return _BOT_CALLS[name]


# ══════════════════════════════════════════════════════════════════
#  1. CHATGPT — kẻ săn mồi: ưu tiên ăn để dài, lõi an toàn đầy đủ
# ══════════════════════════════════════════════════════════════════
def bot_chatgpt(snake, foods, others):
    mv, _ = _think(snake, foods, others, W_CHATGPT, depth=1, budget=0.008)
    return mv


# ══════════════════════════════════════════════════════════════════
#  2. OWEN — kẻ chiếm đất: tối đa lãnh thổ Voronoi, bóp vùng địch
# ══════════════════════════════════════════════════════════════════
def bot_owen(snake, foods, others):
    mv, _ = _think(snake, foods, others, W_OWEN, depth=1, budget=0.008)
    return mv


# ══════════════════════════════════════════════════════════════════
#  3. GEMINI — kẻ dồn góc: thưởng cực lớn khi nhốt được địch + mồi bẫy
# ══════════════════════════════════════════════════════════════════
def bot_gemini(snake, foods, others):
    mv, ctx = _think(snake, foods, others, W_GEMINI, depth=1, budget=0.008)
    if _tick('gemini') % 5 == 0 and ctx['eh']:
        spot = _lure(ctx, mv)
        if spot:
            return mv, {'type': 'decoy_food', 'target': spot}
    return mv


# ══════════════════════════════════════════════════════════════════
#  4. DEEPSEEK — nhà tiên tri: tìm kiếm trước 2 nước, cân bằng mọi mặt
# ══════════════════════════════════════════════════════════════════
def bot_deepseek(snake, foods, others):
    mv, _ = _think(snake, foods, others, W_DEEPSEEK, depth=2, budget=0.012)
    return mv


# ══════════════════════════════════════════════════════════════════
#  5. CLAUDE — BOSS: đủ mọi vũ khí + lặp sâu dần + khai thác điểm yếu SODA
#   • CLAUDE_LEVEL 0–100: độ sâu tìm kiếm, thời gian nghĩ, tỉ lệ cố ý sai.
#   • Đọc thống kê kiểu chết của SODA (lưu qua các trận trong
#     replay/soda_deaths.json) rồi tăng đúng vũ khí khắc chế.
#   • Ưu tiên săn SODA (soda_bonus) — boss là bạn tập của RL.
#   • Mồi bẫy đặt vào túi cụt sát đầu SODA.
# ══════════════════════════════════════════════════════════════════
def _claude_weights() -> dict:
    W = dict(W_CLAUDE)
    tot = sum(_SODA_DEATHS.values())
    if tot >= 10:
        W['trap']    *= 1.0 + _SODA_DEATHS['body'] / tot        # hay đâm thân → dồn sát
        W['squeeze'] *= 1.0 + 1.5 * _SODA_DEATHS['self'] / tot  # hay tự nhốt → bóp chỗ
        W['terr']    *= 1.0 + _SODA_DEATHS['wall'] / tot        # hay đâm tường → giữ trung tâm
    return W


def bot_claude(snake, foods, others):
    lvl = max(0, min(100, int(CLAUDE_LEVEL)))
    depth = 1 if lvl < 40 else (2 if lvl < 70 else 3)
    budget = BOT_TIME_BUDGET * (0.4 + 0.6 * lvl / 100.0)
    blunder = (100 - lvl) / 250.0
    mv, ctx = _think(snake, foods, others, _claude_weights(),
                     depth=depth, budget=budget, blunder=blunder)
    if lvl >= 50 and _tick('claude') % 4 == 0 and ctx['eh']:
        spot = _lure(ctx, mv, soda_only=True) or _lure(ctx, mv)
        if spot:
            return mv, {'type': 'decoy_food', 'target': spot}
    return mv


# ══════════════════════════════════════════════════════════════════
#  6. GROK — kẻ liều: ham ăn, ham giết, chấp nhận không gian hẹp hơn
# ══════════════════════════════════════════════════════════════════
def bot_grok(snake, foods, others):
    mv, _ = _think(snake, foods, others, W_GROK, depth=1, budget=0.008)
    return mv


BOT_FN = [bot_chatgpt, bot_owen, bot_gemini, bot_deepseek, bot_claude, bot_grok]


# ══════════════════════════════════════════════════════════════════
#  ML AGENT  — SODA + Butterfly + Manifold
# ══════════════════════════════════════════════════════════════════
_agent_history = [deque(maxlen=200) for _ in range(N_ML)]
_last_prompt   = [None] * N_ML

# ── [DQN-SWITCH v2] ctypes handles + transition logging ────────────────────
_ACTION_IDX = {'U': 0, 'D': 1, 'L': 2, 'R': 3}
# Cache handle per agent: {agent_idx: (VD5Handle, mtime_at_load)}
# Reload tự động khi model đã được finetune (mtime thay đổi).
_vd5_cache: dict = {}
# pending[i] = (state_vec, action_idx, prev_len, prev_head, prev_food) chờ biết
# kết quả ở bước kế tiếp để tính reward thật (khớp reward scheme vd5_dqn.cpp:
# +10 ăn mồi, -10 chết, +0.1 tiến gần mồi, -0.11 rời xa)
_pending   = [None] * N_ML
_tx_counts = [0] * N_ML
_ML_STATS  = [[0, 0] for _ in range(N_ML)]   # [số lần hỏi, số lần dùng nước của mô hình]


def _get_vd5_handle(agent_idx: int, model_path: str) -> 'VD5Handle | None':
    """Trả handle ctypes cho agent, tự reload nếu model đã finetune (mtime đổi)."""
    if not model_path or not os.path.exists(model_path):
        return None
    try:
        mtime = os.path.getmtime(model_path)
    except OSError:
        return None
    cached = _vd5_cache.get(agent_idx)
    if cached and cached[0].model_path == model_path and abs(cached[1] - mtime) < 0.5:
        return cached[0]
    try:
        h = VD5Handle(model_path)
        _vd5_cache[agent_idx] = (h, mtime)
        return h
    except VD5LibError as e:
        _DEBUG_LOG.append(f'[agent{agent_idx}] VD5Handle load fail: {e!r}')
        return None


def _encode_agent_state(agent_idx: int, snake: list, foods: list, others: list):
    """State 15 chiều thật — C++ encoder qua ctypes. Trả về (state_list, food_used)."""
    food = _nearest_food(snake[0], foods)
    model_path = get_model_paths()[agent_idx]
    h = _get_vd5_handle(agent_idx, model_path)
    if h is None:
        return [0.0] * _DQN_STATE_DIM, food
    all_snakes = [snake] + list(others)
    board_b = build_board_bytes(all_snakes, foods)
    head_b  = build_head_bytes(snake)
    state = h.encode(board_b, head_b)
    return state, food


def _log_transition(agent_idx: int, s, a_idx: int, r: float, s2, done: bool) -> None:
    """Ghi 1 transition thật (không phải imitation) vào file để finetune sau."""
    path = os.path.join(DATADIR, f'agent_{agent_idx}_transitions.csv')
    row = list(s) + [a_idx, r] + list(s2) + [1 if done else 0]
    line = ','.join(f'{v:.6f}' if isinstance(v, float) else str(v) for v in row)
    try:
        with open(path, 'a') as f:
            f.write(line + '\n')
    except Exception:
        return
    _tx_counts[agent_idx] += 1
    if _tx_counts[agent_idx] % 500 == 0:
        try:
            with open(path) as f:
                all_lines = f.readlines()
            if len(all_lines) > FINETUNE_MAX_TX:
                with open(path, 'w') as f:
                    f.writelines(all_lines[-FINETUNE_MAX_TX:])
        except Exception:
            pass


def _build_soda_prompt(agent_idx: int, snake: list, foods: list,
                        others: list) -> str:
    soda  = _soda_agents[agent_idx]
    hd    = snake[0]
    food  = _nearest_food(hd, foods)
    dr, dc = food[0] - hd[0], food[1] - hd[1]

    # Kalman-predicted nearest enemy
    near_pred, best_d = None, 999
    for j, o in enumerate(others):
        if not o:
            continue
        pred = soda.update_kalman(j, o[0])
        d    = abs(pred[0] - hd[0]) + abs(pred[1] - hd[1])
        if d < best_d:
            best_d, near_pred = d, pred
    ex = (near_pred[0] - hd[0]) if near_pred else 0
    ey = (near_pred[1] - hd[1]) if near_pred else 0

    # Danger directions
    all_blocked: set = set(snake[1:])
    for o in others:
        all_blocked.update(o)
    danger = ''.join(
        a for a, (r, c) in zip(ACTIONS, [(-1, 0), (1, 0), (0, -1), (0, 1)])
        if not (0 <= hd[0]+r < BOARD and 0 <= hd[1]+c < BOARD)
        or (hd[0]+r, hd[1]+c) in all_blocked
    ) or 'N'

    # Space per direction
    sp_str = ''
    for a, (r, c) in zip(ACTIONS, [(-1, 0), (1, 0), (0, -1), (0, 1)]):
        nxt = (hd[0]+r, hd[1]+c)
        if not (0 <= nxt[0] < BOARD and 0 <= nxt[1] < BOARD) or nxt in all_blocked:
            sp_str += 'X'
        else:
            sp = _flood_fill(nxt, all_blocked - {snake[-1]})
            sp_str += 'H' if sp >= 10 else ('M' if sp >= 5 else 'L')

    # Manifold gradient
    mg_r, mg_c = _manifold.manifold_gradient(hd)

    # Butterfly attention context
    all_features = [
        _soda_agents[i].feature if i < N_ML else [0.0] * 8
        for i in range(N)
    ]
    attended  = _butterfly.compute_attention(all_features)
    attn_self = attended[agent_idx]

    return (
        f"dr:{dr:+d} dc:{dc:+d} ex:{ex:+d} ey:{ey:+d} "
        f"danger:{danger} space:{sp_str} "
        f"mg:{mg_r:+.1f},{mg_c:+.1f} "
        f"sigma:{soda.sigma:.2f} phi:{soda.phi:.2f} "
        f"stab:{'1' if soda.stabilization_mode else '0'} "
        f"attn:{attn_self[0]:+.2f},{attn_self[2]:+.2f} move:"
    )


def _ask_ml_agent(model_path, agent_idx: int, snake: list,
                   foods: list, others: list) -> str:
    """
    Query a single ML agent. Thread-safe.
    Called inside ThreadPoolExecutor workers — [OPT-1].
    """
    soda = _soda_agents[agent_idx]
    soda.encode_feature(snake, foods, others)
    soda.update_lyapunov(snake[0] if snake else None)
    soda.update_curiosity(snake[0] if snake else None)

    safe = _safe_moves_local(snake, others)
    all_blocked: set = set(snake[1:])
    for o in others:
        all_blocked.update(o)
    # [ANTI-CORNER] không chỉ an toàn tức thời — phải còn đủ chỗ chứa cả
    # thân rắn, nếu không thì DQN lẫn SODA fallback đều dễ tự lùa mình vào
    # ngõ cụt (xem _survival_candidates()).
    candidates = _survival_candidates(snake, others, safe, all_blocked)
    env_grad = sum(
        _manifold.danger_at((snake[0][0]+r, snake[0][1]+c))
        for r, c in [(-1, 0), (1, 0), (0, -1), (0, 1)]
    ) / 4.0
    soda.update_entropy(len(safe), env_grad)

    # [DQN-SWITCH] state 15 chiều thật của bước NÀY (dùng để quyết định + để
    # làm s2 của transition đã lưu ở bước TRƯỚC — vì lúc đó chưa biết kết quả).
    state, food_used = _encode_agent_state(agent_idx, snake, foods, others)

    if _pending[agent_idx] is not None:
        p_state, p_action, p_len, p_head, p_food = _pending[agent_idx]
        cur_len = len(snake)
        if cur_len > p_len:
            reward = 10.0                      # ăn mồi
        else:
            prev_dist = abs(p_food[0] - p_head[0]) + abs(p_food[1] - p_head[1])
            new_dist  = abs(p_food[0] - snake[0][0]) + abs(p_food[1] - snake[0][1])
            reward = 0.1 if new_dist < prev_dist else -0.11
        _log_transition(agent_idx, p_state, p_action, reward, state, done=False)
        soda.record_transition(soda.feature, ACTIONS[p_action], reward)

    move = None
    _ML_STATS[agent_idx][0] += 1

    if model_path and os.path.exists(model_path):
        try:
            h = _get_vd5_handle(agent_idx, model_path)
            if h is not None:
                all_snakes = [snake] + list(others)
                board_b = build_board_bytes(all_snakes, foods)
                head_b  = build_head_bytes(snake)
                a_idx = h.step(board_b, head_b)
                ch = ACTION_IDX_TO_CHAR.get(a_idx)
                if ch:
                    if ch in candidates:
                        move = ch
                        _ML_STATS[agent_idx][1] += 1
                    _DEBUG_LOG.append(
                        f'[{NAMES[agent_idx]}] action={ch} '
                        f'safe={safe} cand={candidates} used_model={move is not None}'
                    )
        except Exception as e:
            _DEBUG_LOG.append(f'[{NAMES[agent_idx]}] EXCEPTION: {e!r}')

    # SODA-aware manifold fallback (dùng khi model chưa có / infer lỗi / hết giờ)
    if move is None and candidates:
        def soda_score(a: str) -> float:
            dr, dc = MOVES[a]
            nxt    = (snake[0][0] + dr, snake[0][1] + dc)
            ff     = _flood_fill(nxt, all_blocked - {snake[-1]})
            mf     = _manifold.tangent_move_score(snake[0], nxt)
            novelty = 0.5 if nxt not in soda.visited else 0.0
            noise   = random.gauss(0, soda.sigma * 2)
            return ff + mf * 3 + novelty * soda.phi * 5 + noise
        move = max(candidates, key=soda_score)

    if move:
        _pending[agent_idx] = (state, _ACTION_IDX[move], len(snake), snake[0], food_used)
        maybe_schedule_finetune(agent_idx, model_path)
    return move


def on_agent_death(agent_idx: int) -> None:
    """[DQN-SWITCH] Chốt transition cuối cùng (done=True, reward=-10 khớp
    vd5_dqn.cpp) rồi finetune ngay — đây là lúc quan trọng nhất để agent
    "rút kinh nghiệm" từ cái chết, giống hệt tinh thần code cũ."""
    soda       = _soda_agents[agent_idx]
    model_path = get_model_paths()[agent_idx]
    if _pending[agent_idx] is not None:
        p_state, p_action, p_len, p_head, p_food = _pending[agent_idx]
        _log_transition(agent_idx, p_state, p_action, -float(REWARD_KILL),
                         p_state, done=True)
        soda.record_transition(soda.feature, ACTIONS[p_action], -REWARD_KILL)
    _pending[agent_idx] = None
    pg = soda.compute_policy_gradient()
    _butterfly.update_weights(pg)
    maybe_schedule_finetune(agent_idx, model_path)


_last_sabotage_step: dict = {}   # {agent_idx: step_n cuối cùng kích hoạt sabotage}
_sabotage_log_ref: list = []     # feed messages cho UI (được main() gắn vào)


def _apply_sabotage(agent_idx: int, sab: dict, snakes: list, foods: list,
                     step_n: int, scores: list = None) -> None:
    """
    Cổng DUY NHẤT được phép tạo hiệu ứng 'gian lận hợp pháp'. Bot không bao
    giờ tự sửa snakes/foods — chỉ đăng ký Ý ĐỊNH, engine kiểm tra + trả giá.
    Có cooldown để tránh spam, có cost trừ điểm để 'gian lận' luôn phải trả giá
    (đúng tinh thần sinh tồn: hại người khác nhưng bản thân cũng chịu rủi ro).
    """
    last = _last_sabotage_step.get(agent_idx, -999)
    if step_n - last < SABOTAGE_COOLDOWN:
        return
    kind = sab.get('type')
    name = NAMES[agent_idx]

    if kind == 'decoy_food' and len(foods) < MAX_FOODS + MAX_DECOY:
        target = sab.get('target')
        occupied = set(foods)
        for s_ in snakes:
            if s_:
                occupied.update(s_)
        if (isinstance(target, (tuple, list)) and len(target) == 2
                and 0 <= target[0] < BOARD and 0 <= target[1] < BOARD
                and (int(target[0]), int(target[1])) not in occupied):
            foods.append((int(target[0]), int(target[1])))
            _last_sabotage_step[agent_idx] = step_n
            if scores is not None:
                scores[agent_idx] = max(0, scores[agent_idx] - SABOTAGE_COST)
            _sabotage_log_ref.append(
                (agent_idx, step_n, f' s{step_n:05d} ⚔{name} tung mồi giả! (-{SABOTAGE_COST}p)'))
            return

    if kind in ('taunt', 'false_signal', 'zone_denial'):
        # Hiệu ứng thuần tâm lý/log — không đổi state vật lý, chỉ ghi nhận
        # cho hệ thống điểm "kills_via_sabotage" đo lường ở vòng phân tích.
        _last_sabotage_step[agent_idx] = step_n
        if scores is not None:
            scores[agent_idx] = max(0, scores[agent_idx] - SABOTAGE_COST // 2)
        _sabotage_log_ref.append(
            (agent_idx, step_n, f' s{step_n:05d} ⚔{name} sabotage:{kind} (-{SABOTAGE_COST//2}p)'))


def get_all_actions(snakes: list, foods: list, step_counter=(0,), scores=None) -> list:
    """
    Parallel ML inference + synchronous bot actions.
    [OPT-1] ThreadPoolExecutor for 6 ML agents; bots are pure Python.
    """
    actions = [None] * N

    # ── ML agents: synchronous ctypes (< 0.1 ms/call, no subprocess) ──
    alive_ml = [i for i in range(N_ML) if snakes[i]]
    for i in alive_ml:
        others = [snakes[j] for j in range(N) if j != i and snakes[j]]
        try:
            actions[i] = _ask_ml_agent(get_model_paths()[i], i, snakes[i], foods, others)
        except Exception:
            pass

    # ── Boss bots: synchronous (pure Python, fast) ──
    # [P0-FIX] others/foods truyền dạng TUPLE bất biến — bot có sửa/xóa
    # thoải mái trên bản sao cục bộ, KHÔNG BAO GIỜ chạm được state thật
    # của engine. Đây là lớp cách ly bắt buộc sau vụ bot_gemini v1 tự ý
    # del o[1:] / ghi đè foods[0] làm hỏng thân toàn bộ agent khác.
    for i in range(N_ML, N):
        if snakes[i]:
            others_immut = tuple(
                tuple(tuple(p) for p in snakes[j])
                for j in range(N) if j != i and snakes[j]
            )
            foods_immut = tuple(tuple(f) for f in foods)
            snake_immut = tuple(tuple(p) for p in snakes[i])
            _BOT_VIEW_IDS[:] = [j for j in range(N) if j != i and snakes[j]]
            _t0 = time.perf_counter()
            try:
                result = BOT_FN[i - N_ML](snake_immut, foods_immut, others_immut)
            except Exception as e:
                result = None
                _DEBUG_LOG.append(f'[{NAMES[i]}] BOT LỖI: {e!r}')
            _bt = _BOT_TIME.setdefault(NAMES[i], [0.0, 0])
            _bt[0] += time.perf_counter() - _t0
            _bt[1] += 1

            # ── Sabotage protocol chính thức ──────────────────────────
            # Bot có thể trả về "U"/"D"/"L"/"R" (hợp lệ, không cheat) HOẶC
            # (action, {"type": ..., "cost": int}) để đăng ký sabotage.
            # Engine là bên DUY NHẤT áp dụng hiệu ứng, có validate + trừ
            # điểm + log — bot không bao giờ tự tay sửa state của ai khác.
            mv, sab = None, None
            if isinstance(result, tuple) and len(result) == 2:
                mv, sab = result
            else:
                mv = result

            actions[i] = mv if mv in ACTIONS else None
            if sab and isinstance(sab, dict):
                _apply_sabotage(i, sab, snakes, foods, step_counter[0], scores)

    # [FIX v11] rắn còn sống mà không có nước đi (model/bot lỗi, bị vây)
    # trước đây BIẾN MẤT không để lại sự kiện → không ai được tính mạng hạ,
    # SODA không được on_agent_death() để rút kinh nghiệm. Nay cho đi thẳng
    # theo hướng hiện tại, để vật lý xử lý va chạm đúng luật.
    for i in range(N):
        if snakes[i] and actions[i] is None:
            sn = snakes[i]
            if len(sn) >= 2:
                d = (sn[0][0] - sn[1][0], sn[0][1] - sn[1][1])
                actions[i] = next((a for a, m in MOVES.items() if m == d), 'U')
            else:
                actions[i] = 'U'

    return actions


# ══════════════════════════════════════════════════════════════════
#  CURSES UI
# ══════════════════════════════════════════════════════════════════
def main(sc) -> None:
    curses.curs_set(0)
    curses.start_color()
    curses.use_default_colors()

    # Color pairs
    for i, col_id in enumerate([
        curses.COLOR_GREEN, curses.COLOR_RED, curses.COLOR_BLUE,
        curses.COLOR_YELLOW, curses.COLOR_MAGENTA, curses.COLOR_CYAN,
    ]):
        curses.init_pair(i + 1, col_id, -1)
    curses.init_pair(7,  curses.COLOR_WHITE,   -1)
    curses.init_pair(8,  curses.COLOR_RED,     -1)
    curses.init_pair(9,  curses.COLOR_CYAN,    -1)
    curses.init_pair(10, curses.COLOR_YELLOW,  -1)
    curses.init_pair(11, curses.COLOR_WHITE,   -1)
    curses.init_pair(12, curses.COLOR_YELLOW,  -1)
    curses.init_pair(13, curses.COLOR_GREEN,   -1)
    curses.init_pair(14, curses.COLOR_BLUE,    -1)

    CP_ML  = [curses.color_pair(i + 1) for i in range(N_ML)]
    CP_BOT = [
        curses.color_pair(7)  | curses.A_REVERSE,   # ChatGPT
        curses.color_pair(8)  | curses.A_REVERSE,   # OWEN
        curses.color_pair(9)  | curses.A_REVERSE,   # Gemini
        curses.color_pair(10) | curses.A_REVERSE,   # Deepseek
        curses.color_pair(13) | curses.A_REVERSE,   # CLAUDE
        curses.color_pair(14) | curses.A_REVERSE,   # Grok
    ]
    CP    = CP_ML + CP_BOT
    CW    = curses.color_pair(11)
    CY    = curses.color_pair(12)
    CDIM  = curses.color_pair(11) | curses.A_DIM
    CBOLD = curses.color_pair(11) | curses.A_BOLD
    CGN   = curses.color_pair(13) | curses.A_BOLD

    scores       = [0] * N
    kills_total  = [0] * N
    foods_total  = [0] * N
    battle_num   = 0
    death_log    = deque(maxlen=20)
    show_manifold = False

    # ── safe addstr ──
    def _put(y: int, x: int, text: str, attr: int = 0) -> None:
        try:
            sc.addstr(y, x, text, attr)
        except curses.error:
            pass

    # ── draw_game ─────────────────────────────────────────────────
    def draw_game(snakes: list, foods: list, step_n: int,
                  speed: float, paused: bool, feed: deque) -> None:
        sh, sw = sc.getmaxyx()
        OR     = 6
        CW_cell= max(1, (sw - 2) // BOARD)
        bw     = BOARD * CW_cell
        OC     = max(1, (sw - bw) // 2)

        sc.erase()   # [OPT-3] single erase

        _put(0, 0,
             f' VAN DOANH v10.1 SODA · BATTLE #{battle_num}'[:sw-1],
             CY | curses.A_BOLD)
        status = f'spd:{speed:.2f}{"  PAUSED" if paused else ""}  step:{step_n:05d} '
        _put(0, max(0, sw - len(status) - 1), status[:sw-1], CW)

        # Agent status rows (ML agents)
        slot = max(14, sw // 3)
        for row_range, row_y in [((0, 3), 1), ((3, 6), 2)]:
            for i in range(*row_range):
                alive = bool(snakes[i])
                ln    = len(snakes[i]) if alive else 0
                if i < N_ML:
                    soda = _soda_agents[i]
                    tag  = (f'{SNAKE_CH[i]}{NAMES[i][:4]} {scores[i]}p '
                            f'l:{ln:02d} σ:{soda.sigma:.1f}φ:{soda.phi:.1f}')
                else:
                    tag  = f'{SNAKE_CH[i]}{NAMES[i][:5]} {scores[i]}p l:{ln:02d}'
                if not alive:
                    tag += ' ✗'
                _put(row_y, (i % 3) * slot, tag[:slot-1],
                     CP[i] | (curses.A_BOLD if alive else curses.A_DIM))

        # Bot status row
        bslot = max(9, sw // 5)
        for i in range(N_ML, N):
            alive = bool(snakes[i])
            ln    = len(snakes[i]) if alive else 0
            tag   = f'[BOT]{SNAKE_CH[i]}{NAMES[i][:5]} {scores[i]}p l:{ln:02d}'
            if not alive:
                tag += ' ✗'
            _put(3, (i - N_ML) * bslot, tag[:bslot-1],
                 CP[i] | (curses.A_BOLD if alive else curses.A_DIM))

        _put(4, 0, '─' * (sw - 1), CDIM)

        # Board border
        _put(OR - 1, OC - 1, '╔' + '═' * bw + '╗', CBOLD)
        for r in range(BOARD):
            _put(OR + r, OC - 1, '║', CBOLD)
            dot = ('·' + ' ' * (CW_cell - 1))[:CW_cell]
            for c in range(BOARD):
                if show_manifold:
                    d   = _manifold.danger_at((r, c))
                    ch  = '·' if d < 0.2 else ('░' if d < 0.4
                           else ('▒' if d < 0.7 else '▓'))
                    cell = (ch + ' ' * (CW_cell - 1))[:CW_cell]
                    attr = CDIM if d < 0.4 else (curses.color_pair(8) | curses.A_DIM)
                else:
                    cell, attr = dot, CDIM
                _put(OR + r, OC + c * CW_cell, cell, attr)
            _put(OR + r, OC + bw, '║', CBOLD)
        _put(OR + BOARD, OC - 1, '╚' + '═' * bw + '╝', CBOLD)

        # Foods
        for fi, food in enumerate(foods):
            fc = (FOOD_CH[fi % len(FOOD_CH)] + ' ' * (CW_cell - 1))[:CW_cell]
            _put(OR + food[0], OC + food[1] * CW_cell, fc, CW | curses.A_BOLD)

        # Snakes
        for i, snake in enumerate(snakes):
            if not snake:
                continue
            seg = (SNAKE_CH[i] + ' ' * (CW_cell - 1))[:CW_cell]
            for seg_idx, (r, c) in enumerate(snake):
                attr = CP[i] | curses.A_BOLD
                if seg_idx == 0 and i < N_ML and _soda_agents[i].stabilization_mode:
                    attr |= curses.A_BLINK
                _put(OR + r, OC + c * CW_cell, seg, attr)

        # Kill-feed
        fy = OR + BOARD + 1
        for k, line in enumerate(list(feed)[-2:]):
            _put(fy + k, 0, line[:sw-1], CDIM)

        # Training status
        tx_col = max(0, sw // 2)
        for k, (_, status_str) in enumerate(_training_status.items()):
            _put(fy + k, tx_col, status_str[:sw-tx_col-1], CGN)

        # [DEBUG] AI inference diagnostics — xem agent có thực sự dùng model không
        dy = fy + 3
        _put(dy, 0, ' DEBUG: model usage (last events) '[:sw-1], CY | curses.A_BOLD)
        for k, line in enumerate(list(_DEBUG_LOG)[-6:]):
            _put(dy + 1 + k, 0, line[:sw-1], CDIM)

        _put(sh - 1, 0,
             ' [+/-]spd [p]pause [r]restart [m]manifold [q]quit'[:sw-1],
             CDIM)
        sc.refresh()   # [OPT-3] single refresh

    # ── draw_result ───────────────────────────────────────────────
    def draw_result(snakes: list, winner: int, step_n: int) -> None:
        sh, sw = sc.getmaxyx()
        sc.clear()
        box_w = min(60, sw - 2)
        cx    = max(0, (sw - box_w) // 2)

        def bl(y: int, content: str, attr: int = 0) -> None:
            line = '║' + content + '║'
            try:
                sc.addstr(y, cx, line[:sw-1], attr or CBOLD)
            except curses.error:
                pass

        def be(y: int, L: str = '╔', M: str = '═', R: str = '╗') -> None:
            line = L + M * (box_w - 2) + R
            try:
                sc.addstr(y, cx, line[:sw-1], CBOLD)
            except curses.error:
                pass

        ctr = lambda s: s.center(box_w - 2)
        y   = max(1, sh // 2 - 12)

        be(y); y += 1
        bl(y, ctr(f' SNAKE AI v10.1  SODA ARENA  ·  BATTLE #{battle_num} '),
           CY | curses.A_BOLD); y += 1
        bl(y, ctr(' SODA + Butterfly Attention + Manifold Navigation '),
           CDIM); y += 1
        be(y, '╠', '═', '╣'); y += 1

        if winner >= 0:
            label = '[BOT]' if winner >= N_ML else '[SODA-AI]'
            bl(y, ctr('')); y += 1
            bl(y, ctr(f'{SNAKE_CH[winner]} {label} {NAMES[winner].upper()} WINS!'),
               CP[winner] | curses.A_BOLD); y += 1
            bl(y, ctr(f'survived {step_n} steps')); y += 1
            if winner < N_ML:
                soda = _soda_agents[winner]
                bl(y, ctr(
                    f'σ={soda.sigma:.3f} φ={soda.phi:.3f} V={soda.lyapunov_V:.1f}'
                )); y += 1
            bl(y, ctr('')); y += 1
        else:
            bl(y, ctr('─── D R A W ───'), CBOLD); y += 2

        be(y, '╠', '═', '╣'); y += 1
        bl(y, ctr(' SCOREBOARD '), CBOLD); y += 1
        be(y, '╠', '═', '╣'); y += 1

        max_sc = max(scores) if max(scores) > 0 else 1
        for i in sorted(range(N), key=lambda i: -scores[i]):
            bar   = '█' * int(scores[i] / max_sc * 8) + '░' * (8 - int(scores[i] / max_sc * 8))
            dead  = '  ' if snakes[i] else '✗ '
            crown = ' 👑' if i == winner else '   '
            tag   = '[BOT]' if i >= N_ML else '[SODA]'
            row   = (f' {dead}{SNAKE_CH[i]}{NAMES[i]:<5} {tag} '
                     f'{bar} {scores[i]:3d}p k:{kills_total[i]} f:{foods_total[i]}{crown}')
            bl(y, ctr(row), CP[i] | (curses.A_BOLD if i == winner else 0)); y += 1

        ai_pts  = sum(scores[:N_ML])
        bot_pts = sum(scores[N_ML:])
        be(y, '╠', '═', '╣'); y += 1
        bl(y, ctr(f' SODA-AI: {ai_pts}p   BOT: {bot_pts}p '), CBOLD); y += 1
        if   ai_pts > bot_pts: bl(y, ctr(' ✅ SODA AI WIN! '),     CY | curses.A_BOLD); y += 1
        elif bot_pts > ai_pts: bl(y, ctr(' BOT WIN! Adjust SODA! '), curses.color_pair(2) | curses.A_BOLD); y += 1
        else:                  bl(y, ctr(' DRAW! '), CBOLD); y += 1

        # SODA metrics
        be(y, '╠', '═', '╣'); y += 1
        bl(y, ctr(' SODA AGENT METRICS '), CBOLD); y += 1
        for i in range(N_ML):
            soda = _soda_agents[i]
            row  = (f' {SNAKE_CH[i]}{NAMES[i]:<5} '
                    f'σ:{soda.sigma:.2f} φ:{soda.phi:.2f} '
                    f'V:{soda.lyapunov_V:.0f} '
                    f'{"⚠STAB" if soda.stabilization_mode else "OK   "}')
            try:
                bl(y, ctr(row), CP[i]); y += 1
            except Exception:
                y += 1

        if death_log:
            be(y, '╠', '═', '╣'); y += 1
            bl(y, ctr(' DEATH LOG '), CBOLD); y += 1
            for entry in list(death_log)[-3:]:
                bl(y, ctr(entry), CDIM); y += 1

        be(y, '╠', '═', '╣'); y += 1
        bl(y, ctr('  [R] New Battle      [Q] Quit  '), CBOLD); y += 1
        be(y, '╚', '═', '╝')
        sc.refresh()

    # ── battle loop ───────────────────────────────────────────────
    def run_battle() -> bool:
        nonlocal battle_num, show_manifold
        battle_num += 1
        get_model_paths(refresh=True)

        snakes, foods = reset_game()
        step_n  = 0
        speed   = 0.09
        paused  = False
        feed    = deque(maxlen=6)
        dead_this_battle: set = set()

        for i in range(N_ML):
            _agent_history[i].clear()
            _last_prompt[i] = None
            _soda_agents[i].visited.clear()

        for idx, mp in enumerate(get_model_paths()):
            short = os.path.relpath(mp, MODELDIR) if mp else 'soda-fallback'
            feed.append(f' {SNAKE_CH[idx]}{NAMES[idx]}: {short}')

        sc.nodelay(True)

        while True:
            step_n += 1

            # Update manifold every 3 steps [OPT-4]
            if step_n % 3 == 0:
                _manifold.update_field(snakes, step_n)

            alive = [i for i in range(N) if snakes[i]]

            if len(alive) <= 1 or step_n > MAX_STEPS:
                if len(alive) <= 1:
                    w = alive[0] if len(alive) == 1 else -1
                else:   # [FIX v11] quá MAX_STEPS: con dài nhất thắng
                    w = max(alive, key=lambda i: (len(snakes[i]), scores[i]))
                if w >= 0:
                    scores[w] += REWARD_WIN
                _butterfly.update_weights(1.0 if w < N_ML else -0.5)
                _save_soda_deaths()
                draw_result(snakes, w, step_n)
                sc.nodelay(False)
                while True:
                    k = sc.getch()
                    if k == ord('q'):
                        return False
                    if k == ord('r'):
                        return True

            # Survival bonus every 50 steps
            if step_n % 50 == 0:
                for i in alive:
                    scores[i] += REWARD_SURVIVE

            # ── Actions: parallel ML + sync bots ──
            actions = get_all_actions(snakes, foods, step_counter=(step_n,), scores=scores)

            # ── Physics ──
            snakes, foods, evs = game_step_local(snakes, actions, foods)

            # ── Drain sabotage log (P0-safe: chỉ đọc feed, không sửa state) ──
            while _sabotage_log_ref:
                _, _, smsg = _sabotage_log_ref.pop(0)
                feed.append(smsg)

            # ── Process events ──
            for ev in evs:
                if ev[0] == 'kill':
                    kl, vi = ev[1], ev[2]
                    if vi not in dead_this_battle:
                        dead_this_battle.add(vi)
                        kills_total[kl] += 1
                        scores[kl]      += REWARD_KILL
                        msg = (f' s{step_n:05d} '
                               f'{SNAKE_CH[kl]}{NAMES[kl]} ──► ✗ {NAMES[vi]}')
                        feed.append(msg); death_log.append(msg)
                        if vi < N_ML:
                            _record_soda_death('body')
                            on_agent_death(vi)
                        if kl < N_ML:
                            _butterfly.update_weights(0.3)

                elif ev[0] in ('wall', 'self'):
                    vi = ev[1]
                    if vi not in dead_this_battle:
                        dead_this_battle.add(vi)
                        msg = f' s{step_n:05d} {NAMES[vi]} ✗ {ev[0]}'
                        feed.append(msg); death_log.append(msg)
                        if vi < N_ML:
                            _record_soda_death(ev[0])
                            on_agent_death(vi)

                elif ev[0] == 'eat':
                    ag, ln = ev[1], ev[2]
                    foods_total[ag] += 1
                    scores[ag]      += REWARD_FOOD
                    feed.append(f' s{step_n:05d} {SNAKE_CH[ag]}{NAMES[ag]} ate len→{ln}')
                    if ag < N_ML:
                        _soda_agents[ag].rho = min(1.5, _soda_agents[ag].rho + 0.1)

            # ── Render ──
            if not paused:
                draw_game(snakes, foods, step_n, speed, paused, feed)

            # ── Input ──
            k = sc.getch()
            if   k == ord('q'):                   return False
            elif k == ord('r'):                   return True
            elif k == ord('p'):                   paused = not paused
            elif k == ord('m'):                   show_manifold = not show_manifold
            elif k in (ord('+'), ord('=')):       speed = max(0.02, speed - 0.02)
            elif k == ord('-'):                   speed = min(0.50, speed + 0.02)

            if not paused:
                time.sleep(speed)

    while run_battle():
        pass


# ══════════════════════════════════════════════════════════════════
#  CHẾ ĐỘ KHÔNG GIAO DIỆN  (đo đạc hàng loạt trận, ghi CSV)
#    python3 battle_final.py --headless --tran 100
#    python3 battle_final.py --headless --tran 50 --claude-level 60
# ══════════════════════════════════════════════════════════════════
def run_headless(n_battles: int, csv_path: str, max_steps: int) -> None:
    import csv
    wins = [0] * N
    rows = []
    total_steps = 0
    t_start = time.time()
    for b in range(1, n_battles + 1):
        get_model_paths(refresh=True)
        snakes, foods = reset_game()
        scores = [0] * N
        kills = [0] * N
        eaten = [0] * N
        dead: set = set()
        for i in range(N_ML):
            _agent_history[i].clear()
            _soda_agents[i].visited.clear()
            _ML_STATS[i][0] = _ML_STATS[i][1] = 0
        _last_sabotage_step.clear()
        step = 0
        while True:
            step += 1
            if step % 3 == 0:
                _manifold.update_field(snakes, step)
            alive = [i for i in range(N) if snakes[i]]
            if len(alive) <= 1:
                winner = alive[0] if alive else -1
                break
            if step > max_steps:
                winner = max(alive, key=lambda i: (len(snakes[i]), scores[i]))
                break
            if step % 50 == 0:
                for i in alive:
                    scores[i] += REWARD_SURVIVE
            actions = get_all_actions(snakes, foods, step_counter=(step,), scores=scores)
            snakes, foods, evs = game_step_local(snakes, actions, foods)
            _sabotage_log_ref.clear()
            for ev in evs:
                if ev[0] == 'kill':
                    kl, vi = ev[1], ev[2]
                    if vi not in dead:
                        dead.add(vi)
                        kills[kl] += 1
                        scores[kl] += REWARD_KILL
                        if vi < N_ML:
                            _record_soda_death('body')
                            on_agent_death(vi)
                        if kl < N_ML:
                            _butterfly.update_weights(0.3)
                elif ev[0] in ('wall', 'self'):
                    vi = ev[1]
                    if vi not in dead:
                        dead.add(vi)
                        if vi < N_ML:
                            _record_soda_death(ev[0])
                            on_agent_death(vi)
                elif ev[0] == 'eat':
                    eaten[ev[1]] += 1
                    scores[ev[1]] += REWARD_FOOD
        if winner >= 0:
            scores[winner] += REWARD_WIN
            wins[winner] += 1
        _butterfly.update_weights(1.0 if 0 <= winner < N_ML else -0.5)
        _save_soda_deaths()
        total_steps += step
        asked = sum(x[0] for x in _ML_STATS)
        used = sum(x[1] for x in _ML_STATS)
        row = {
            'tran': b,
            'nguoi_thang': NAMES[winner] if winner >= 0 else 'HOA',
            'nhom_thang': ('SODA' if winner < N_ML else 'BOT') if winner >= 0 else '-',
            'so_buoc': step,
        }
        for i in range(N):
            row[f'{NAMES[i]}_song'] = 1 if snakes[i] else 0
            row[f'{NAMES[i]}_dai'] = len(snakes[i]) if snakes[i] else 0
            row[f'{NAMES[i]}_moi'] = eaten[i]
            row[f'{NAMES[i]}_ha'] = kills[i]
            row[f'{NAMES[i]}_diem'] = scores[i]
        row['soda_dung_mohinh_pct'] = round(100.0 * used / asked, 1) if asked else 0.0
        rows.append(row)
        soda_w = sum(wins[:N_ML])
        print(f'Trận {b:4d}/{n_battles}  thắng: {row["nguoi_thang"]:<9} '
              f'bước:{step:5d}  SODA thắng {soda_w}/{b} ({100*soda_w/b:.0f}%)  '
              f'dùng mô hình:{row["soda_dung_mohinh_pct"]}%', flush=True)

    try:
        with open(csv_path, 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
        print(f'\nĐã ghi {csv_path}')
    except Exception as e:
        print(f'\nKhông ghi được CSV: {e!r}')

    print(f'\n══ TỔNG KẾT {n_battles} TRẬN · {time.time() - t_start:.0f} giây · '
          f'trung bình {total_steps / max(1, n_battles):.0f} bước/trận ══')
    for i in sorted(range(N), key=lambda i: -wins[i]):
        tag = 'SODA' if i < N_ML else 'BOT '
        print(f'  {tag} {NAMES[i]:<9} thắng {wins[i]:4d}  ({100 * wins[i] / n_battles:5.1f}%)')
    soda_w = sum(wins[:N_ML])
    print(f'  → SODA {soda_w} trận  |  BOT {sum(wins[N_ML:])} trận  |  hoà '
          f'{n_battles - sum(wins)}')
    print('  Thời gian nghĩ trung bình mỗi nước của bot:')
    for name, (tot, cnt) in _BOT_TIME.items():
        print(f'    {name:<9} {1000 * tot / max(1, cnt):6.2f} ms')
    print(f'  Kiểu chết SODA tích luỹ: {_SODA_DEATHS}')


if __name__ == '__main__':
    import argparse
    _ap = argparse.ArgumentParser(description='Đấu trường rắn VANDOANH v11')
    _ap.add_argument('--headless', action='store_true',
                     help='chạy không giao diện, ghi CSV')
    _ap.add_argument('--tran', type=int, default=20, help='số trận (headless)')
    _ap.add_argument('--csv', default=os.path.join(BASE, 'ket_qua.csv'))
    _ap.add_argument('--claude-level', type=int, default=None,
                     help='độ khó boss CLAUDE 0-100 (mặc định 100)')
    _ap.add_argument('--max-steps', type=int, default=MAX_STEPS)
    _args = _ap.parse_args()
    if _args.claude_level is not None:
        CLAUDE_LEVEL = max(0, min(100, _args.claude_level))
    MAX_STEPS = _args.max_steps
    if _args.headless:
        run_headless(_args.tran, _args.csv, _args.max_steps)
    else:
        curses.wrapper(main)
