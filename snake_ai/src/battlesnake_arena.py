#!/usr/bin/env python3
"""
Battlesnake Arena — Thi đấu nội bộ theo luật chuẩn quốc tế.
Chạy ngay trên máy, không cần mạng, lấy số liệu thực tế.

Luật chuẩn Battlesnake Standard:
  • Board 11×11 (tùy chỉnh được)
  • Health 100 → -1/lượt → 0 = chết đói
  • Ăn mồi: health phục hồi về 100, đuôi không co
  • Head-to-head: rắn dài hơn thắng; bằng nhau → cả hai chết
  • Head-to-body: luôn chết (không phụ thuộc độ dài)
  • Thời gian tối đa: 500 lượt

Reference bots (công khai / tiêu chuẩn thi đấu):
  random    — chọn nước đi an toàn ngẫu nhiên
  hungry    — BFS đến mồi gần nhất
  defensive — tối đa flood-fill space
  tail      — đuổi theo đuôi mình (space-filling)

Usage:
  python battlesnake_arena.py --model models/agent_a.bin --games 500
  python battlesnake_arena.py --model models/agent_a.bin --games 200 \\
      --opponents hungry defensive random --board 11 --n_snakes 4
  python battlesnake_arena.py --model models/agent_a.bin --games 100 --json > results.json

  # So sánh nhiều model:
  python battlesnake_arena.py --models models/agent_a.bin models/agent_b.bin \\
      --games 300 --opponents defensive random
"""

from __future__ import annotations
import struct, random, time, json, os, sys, argparse
from collections import deque
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict

# ── Canonical encoding constants — khớp snake_evo.cpp ────────────────────────
BOARD_SZ  = 20     # normalize bằng training board size
FF_CAP    = 40     # flood-fill cap
STATE_DIM = 48     # canonical 48-dim (khớp snake_evo.cpp)
N_ACTIONS = 4
DR = [-1, 1, 0, 0]   # Up Down Left Right (internal row/col delta)
DC = [0, 0, -1, 1]
BS_DX = {"up": 0, "down":  0, "left": -1, "right": 1}
BS_DY = {"up": 1, "down": -1, "left":  0, "right": 0}
DIRS = ["up", "down", "left", "right"]

# ── Pure-Python VD5DQN01 model (backward compat) ─────────────────────────────

class VD5Model:
    def __init__(self, path: str, label: str = "RL"):
        self.label  = label
        with open(path, "rb") as f:
            if f.read(8) != b"VD5DQN01":
                raise ValueError(f"Model không hợp lệ: {path}")
            self.layers = []
            for _ in range(3):
                in_d, out_d = struct.unpack("<ii", f.read(8))
                nw = in_d * out_d
                W  = list(struct.unpack(f"<{nw}f",    f.read(nw * 4)))
                b  = list(struct.unpack(f"<{out_d}f", f.read(out_d * 4)))
                self.layers.append((in_d, out_d, W, b))
        self.state_dim = self.layers[0][0]

    def forward(self, state: List[float]) -> Tuple[int, List[float]]:
        x = list(state[:self.state_dim])
        for idx, (in_d, out_d, W, b) in enumerate(self.layers):
            y = list(b)
            for o in range(out_d):
                base = o * in_d
                acc  = 0.0
                for i in range(in_d):
                    acc += W[base + i] * x[i]
                y[o] += acc
            x = [max(0.0, v) for v in y] if idx < len(self.layers) - 1 else y
        best = max(range(len(x)), key=lambda i: x[i])
        return best, x


# ── EvoModel: SNKEVO1 format (.evo files from snake_evo) ─────────────────────

class EvoModel:
    """
    Load snake_evo .evo files (SNKEVO1 format).
    Layout: SNKEVO1\x00 (8B) + EVO1 (4B) + 4× DenseLayer(in,out,W,b).
    Dùng enc1→ReLU→enc2→ReLU→policy_head để inference.
    """

    def __init__(self, path: str, label: str = "EvoRL"):
        self.label      = label
        self.net_layers = []
        self.state_dim  = STATE_DIM
        with open(path, "rb") as f:
            magic = f.read(8)
            if magic[:7] != b"SNKEVO1":
                raise ValueError(f"Model không hợp lệ (magic={magic!r}): {path}")
            net_magic = f.read(4)
            if net_magic != b"EVO1":
                raise ValueError(f"Net magic không hợp lệ ({net_magic!r}): {path}")

            def read_layer():
                in_d, out_d = struct.unpack("<ii", f.read(8))
                nw = in_d * out_d
                W = list(struct.unpack(f"<{nw}f",    f.read(nw * 4)))
                b = list(struct.unpack(f"<{out_d}f", f.read(out_d * 4)))
                return in_d, out_d, W, b

            enc1 = read_layer()
            enc2 = read_layer()
            phd  = read_layer()  # policy_head
            # value_head không cần cho action selection
            self.state_dim  = enc1[0]
            self.net_layers = [enc1, enc2, phd]

    def forward(self, state: List[float]) -> Tuple[int, List[float]]:
        x = list(state[:self.state_dim])
        for idx, (in_d, out_d, W, b) in enumerate(self.net_layers):
            y = list(b)
            for o in range(out_d):
                base = o * in_d
                acc  = 0.0
                for i in range(in_d):
                    acc += W[base + i] * x[i]
                y[o] += acc
            x = [max(0.0, v) for v in y] if idx < len(self.net_layers) - 1 else y
        best = max(range(len(x)), key=lambda i: x[i])
        return best, x


def _load_model(path: str, label: str = "RL"):
    """Auto-detect format."""
    with open(path, "rb") as f:
        magic = f.read(8)
    if magic == b"SNKEVO1\x00":
        return EvoModel(path, label=label)
    elif magic == b"VD5DQN01":
        return VD5Model(path, label=label)
    else:
        raise ValueError(f"Unknown model format (magic={magic!r}): {path}")


# ── State encoding ────────────────────────────────────────────────────────────

def _flood_fill(board: List[List[int]], sr: int, sc: int,
                tr: int, tc: int, H: int, W: int) -> int:
    """BFS flood-fill; tail (tr,tc) không chặn."""
    def blocked(r: int, c: int) -> bool:
        if r < 0 or r >= H or c < 0 or c >= W: return True
        if board[r][c] == 1 and not (r == tr and c == tc): return True
        return False
    if blocked(sr, sc): return 0
    vis = {(sr, sc)}
    q   = deque([(sr, sc)])
    cnt = 0
    while q and cnt < FF_CAP:
        r, c = q.popleft(); cnt += 1
        for i in range(4):
            nr, nc = r + DR[i], c + DC[i]
            if (nr, nc) not in vis and not blocked(nr, nc):
                vis.add((nr, nc)); q.append((nr, nc))
    return cnt


def encode_state_48(board: List[List[int]], H: int, W: int,
                    hr: int, hc: int, tr: int, tc: int, length: int,
                    health: int = 100,
                    enemy_heads: Optional[List[Tuple[int, int, int]]] = None,
                    turn: int = 0) -> List[float]:
    """
    Canonical 48-dim state encoder — khớp encode_state_for() trong snake_evo.cpp.
    board[r][c]: 0=empty, 1=body, 2=food.
    enemy_heads: list of (row, col, length) của từng rắn địch còn sống.
    health: health của rắn ta (0-100).
    """
    if enemy_heads is None:
        enemy_heads = []

    def blocked(r: int, c: int) -> bool:
        if r < 0 or r >= H or c < 0 or c >= W: return True
        if board[r][c] == 1 and not (r == tr and c == tc): return True
        return False

    s = [0.0] * STATE_DIM

    # dims 0-3: danger UDLR
    for i in range(4):
        s[i] = 1.0 if blocked(hr + DR[i], hc + DC[i]) else 0.0

    # Tìm mồi gần nhất
    fr, fc, best_d = H // 2, W // 2, 10**9
    food_count = 0
    for r in range(H):
        for c in range(W):
            if board[r][c] == 2:
                food_count += 1
                d = abs(r - hr) + abs(c - hc)
                if d < best_d:
                    best_d = d; fr, fc = r, c

    # dims 4-7: food direction flags UDLR
    s[4] = 1.0 if fr < hr else 0.0
    s[5] = 1.0 if fr > hr else 0.0
    s[6] = 1.0 if fc < hc else 0.0
    s[7] = 1.0 if fc > hc else 0.0

    # dims 8-9: food distance (normalized)
    s[8] = abs(fr - hr) / BOARD_SZ
    s[9] = abs(fc - hc) / BOARD_SZ

    # dims 10-13: flood-fill space UDLR
    for i in range(4):
        nr, nc = hr + DR[i], hc + DC[i]
        s[10 + i] = (0.0 if blocked(nr, nc)
                     else _flood_fill(board, nr, nc, tr, tc, H, W) / FF_CAP)

    # dim 14: my_len / BOARD_SZ²
    s[14] = length / (BOARD_SZ * BOARD_SZ)

    # dims 15-19: nearest enemy info
    n_enemies = len(enemy_heads)
    if enemy_heads:
        sorted_enemies = sorted(enemy_heads, key=lambda e: abs(e[0] - hr) + abs(e[1] - hc))
    else:
        sorted_enemies = []

    if sorted_enemies:
        ehr, ehc, elen = sorted_enemies[0]
        ne_dr   = ehr - hr
        ne_dc   = ehc - hc
        ne_dist = abs(ne_dr) + abs(ne_dc)
        s[15] = ne_dr   / BOARD_SZ
        s[16] = ne_dc   / BOARD_SZ
        s[17] = ne_dist / (BOARD_SZ * 2)
        s[18] = elen    / (BOARD_SZ * BOARD_SZ)
        s[19] = min(length / max(1, elen), 2.0) * 0.5
    else:
        s[15] = s[16] = 0.0
        s[17] = 1.0
        s[18] = s[19] = 0.0

    # dim 20: any enemy head adjacent
    s[20] = 0.0
    for ehr, ehc, _ in enemy_heads:
        if abs(ehr - hr) + abs(ehc - hc) == 1:
            s[20] = 1.0; break

    # dims 21-24: dangerous move UDLR (larger enemy adjacent to that cell)
    for i in range(4):
        nr, nc = hr + DR[i], hc + DC[i]
        s[21 + i] = 0.0
        for ehr, ehc, elen in enemy_heads:
            if abs(ehr - nr) + abs(ehc - nc) <= 1 and elen >= length:
                s[21 + i] = 1.0; break

    # dim 25: fraction enemies alive
    s[25] = n_enemies / 11.0

    # dim 26: health / 100
    s[26] = health / 100.0

    # dims 27-34: 2nd and 3rd nearest enemy (dist, dr, dc, len_ratio) × 2
    for rank in range(1, 3):
        base = 27 + (rank - 1) * 4
        if rank < len(sorted_enemies):
            ehr, ehc, elen = sorted_enemies[rank]
            d = abs(ehr - hr) + abs(ehc - hc)
            s[base]     = d / (BOARD_SZ * 2)
            s[base + 1] = (ehr - hr) / BOARD_SZ
            s[base + 2] = (ehc - hc) / BOARD_SZ
            s[base + 3] = min(length / max(1, elen), 2.0) * 0.5
        else:
            s[base] = 1.0
            s[base + 1] = s[base + 2] = s[base + 3] = 0.0

    # dims 35-38: food competition UDLR
    for i in range(4):
        nr, nc = hr + DR[i], hc + DC[i]
        if blocked(nr, nc):
            s[35 + i] = 0.0; continue
        my_dist = abs(fr - nr) + abs(fc - nc)
        competition = 0.0
        for ehr, ehc, _ in enemy_heads:
            if abs(ehr - fr) + abs(ehc - fc) < my_dist:
                competition = 1.0; break
        s[35 + i] = competition

    # dims 39-42: deep space lookahead
    for i in range(4):
        nr, nc = hr + DR[i], hc + DC[i]
        if blocked(nr, nc):
            s[39 + i] = 0.0; continue
        nr2, nc2 = nr + DR[i], nc + DC[i]
        if blocked(nr2, nc2):
            s[39 + i] = _flood_fill(board, nr, nc, tr, tc, H, W) / FF_CAP
        else:
            s[39 + i] = _flood_fill(board, nr2, nc2, tr, tc, H, W) / FF_CAP

    # dim 43: total board occupation
    total_cells = H * W
    body_cells  = sum(1 for r in range(H) for c in range(W) if board[r][c] == 1)
    s[43] = body_cells / max(1, total_cells)

    # dim 44: my_len / avg_enemy_len
    if enemy_heads:
        avg_elen = sum(e[2] for e in enemy_heads) / len(enemy_heads)
        s[44] = min(length / max(1, avg_elen), 3.0) / 3.0
    else:
        s[44] = 1.0

    # dim 45: food density
    s[45] = food_count / max(1, total_cells)

    # dim 46: game progress
    s[46] = min(turn / 500.0, 1.0)

    # dim 47: head-to-tail distance
    if tr >= 0 and tc >= 0:
        s[47] = (abs(hr - tr) + abs(hc - tc)) / (BOARD_SZ * 2)
    else:
        s[47] = 0.0

    return s


# Alias cũ để không break các nơi dùng encode_vd5
def encode_vd5(board, H, W, hr, hc, tr, tc, length,
               enemy_heads=None, health=100, turn=0):
    return encode_state_48(board, H, W, hr, hc, tr, tc, length,
                           health=health, enemy_heads=enemy_heads, turn=turn)


# ── Battlesnake game engine ───────────────────────────────────────────────────

@dataclass
class Snake:
    sid:         str
    body:        List[Tuple[int, int]]  # (x,y) BS coords, head first
    health:      int = 100
    alive:       bool = True
    food_eaten:  int = 0
    kills:       int = 0
    turns_alive: int = 0

    @property
    def head(self): return self.body[0]
    @property
    def tail(self): return self.body[-1]
    @property
    def length(self): return len(self.body)
    @property
    def just_ate(self):
        return len(self.body) >= 2 and self.body[-1] == self.body[-2]


MAX_TURNS = 500
START_HEALTH = 100


class BattlesnakeGame:
    """
    Official Battlesnake Standard mode engine.
    Coords Battlesnake: (0,0)=bottom-left, x=col, y=row tăng lên.
    """

    def __init__(self, board_w: int = 11, board_h: int = 11,
                 n_snakes: int = 4, seed: Optional[int] = None):
        self.W = board_w
        self.H = board_h
        self.rng    = random.Random(seed)
        self.snakes: List[Snake] = []
        self.food:   List[Tuple[int, int]] = []
        self.turn   = 0
        self._setup(n_snakes)

    def _setup(self, n: int):
        positions = self._start_positions(n)
        for i, (x, y) in enumerate(positions):
            self.snakes.append(Snake(sid=f"s{i}", body=[(x, y)] * 3,
                                     health=START_HEALTH))
        self._init_food()

    def _start_positions(self, n: int) -> List[Tuple[int, int]]:
        """Vị trí bắt đầu chuẩn thi đấu Battlesnake."""
        W, H = self.W, self.H
        # Các vị trí symmetrical chuẩn
        pool = [
            (1,     1    ), (W-2, H-2),
            (W-2,   1    ), (1,   H-2),
            (W//2,  1    ), (W//2, H-2),
            (1,     H//2 ), (W-2,  H//2),
        ]
        pos = pool[:n]
        self.rng.shuffle(pos)
        return pos

    def _init_food(self):
        occ = {seg for s in self.snakes for seg in s.body}
        # Center food (chuẩn Battlesnake)
        cx, cy = self.W // 2, self.H // 2
        if (cx, cy) not in occ:
            self.food.append((cx, cy))
        # Fill còn lại
        while len(self.food) < len(self.snakes):
            self._spawn_food_random(occ)

    def _spawn_food_random(self, extra_occ=None):
        occ = {seg for s in self.snakes if s.alive for seg in s.body}
        occ.update(self.food)
        if extra_occ:
            occ.update(extra_occ)
        cands = [(x, y) for x in range(self.W) for y in range(self.H)
                 if (x, y) not in occ]
        if cands:
            self.food.append(self.rng.choice(cands))

    # ── Internal grid cho state encoding ─────────────────────────────────────

    def _build_grid(self) -> List[List[int]]:
        """Internal grid: row 0=top. 0=empty, 1=body, 2=food."""
        H, W = self.H, self.W
        g = [[0] * W for _ in range(H)]
        for f in self.food:
            r = (H-1) - f[1]; c = f[0]
            if 0 <= r < H and 0 <= c < W:
                g[r][c] = 2
        for s in self.snakes:
            if not s.alive: continue
            for seg in s.body:
                r = (H-1) - seg[1]; c = seg[0]
                if 0 <= r < H and 0 <= c < W:
                    g[r][c] = 1
        return g

    # ── Battlesnake JSON state cho bot ────────────────────────────────────────

    def get_state(self, idx: int) -> dict:
        you = self.snakes[idx]
        return {
            "turn": self.turn,
            "board": {
                "width": self.W, "height": self.H,
                "food": [{"x": x, "y": y} for x, y in self.food],
                "hazards": [],
                "snakes": [
                    {"id": s.sid, "name": s.sid,
                     "head": {"x": s.head[0], "y": s.head[1]},
                     "body": [{"x": p[0], "y": p[1]} for p in s.body],
                     "health": s.health, "length": s.length}
                    for s in self.snakes if s.alive
                ],
            },
            "you": {
                "id": you.sid, "name": you.sid,
                "head": {"x": you.head[0], "y": you.head[1]},
                "body": [{"x": p[0], "y": p[1]} for p in you.body],
                "health": you.health, "length": you.length,
            },
        }

    # ── Core game step (official rules) ──────────────────────────────────────

    def step(self, moves: List[str]) -> bool:
        """
        Áp dụng 1 lượt. moves[i]: "up"/"down"/"left"/"right".
        Returns True nếu game còn tiếp.
        """
        self.turn += 1

        # Tính head mới cho mỗi rắn sống
        new_heads: Dict[int, Tuple[int, int]] = {}
        for i, s in enumerate(self.snakes):
            if not s.alive: continue
            mv = moves[i] if moves[i] in BS_DX else "up"
            new_heads[i] = (s.head[0] + BS_DX[mv], s.head[1] + BS_DY[mv])

        # Phase 1: health -1
        for s in self.snakes:
            if s.alive:
                s.health -= 1

        # Phase 2: body set (đuôi không tính nếu sẽ vacate)
        body_set: set = set()
        for s in self.snakes:
            if not s.alive: continue
            for j, seg in enumerate(s.body):
                if j == len(s.body) - 1 and not s.just_ate:
                    continue  # đuôi sẽ vacate → không chặn
                body_set.add(seg)

        # Phase 3: tường + đói + body collision
        died: set = set()
        for i, s in enumerate(self.snakes):
            if not s.alive: continue
            nx, ny = new_heads[i]
            if nx < 0 or nx >= self.W or ny < 0 or ny >= self.H:
                died.add(i); continue
            if s.health <= 0:
                died.add(i); continue
            if (nx, ny) in body_set:
                died.add(i)

        # Phase 4: head-to-head
        pos_map: Dict[Tuple, int] = {}
        for i, s in enumerate(self.snakes):
            if not s.alive or i in died: continue
            pos = new_heads[i]
            if pos in pos_map:
                j = pos_map[pos]
                li, lj = s.length, self.snakes[j].length
                if li > lj:
                    died.add(j); s.kills += 1
                elif li < lj:
                    died.add(i); self.snakes[j].kills += 1
                else:
                    died.add(i); died.add(j)
            else:
                pos_map[pos] = i

        # Phase 5: di chuyển + ăn mồi
        food_set = set(map(tuple, self.food))
        for i, s in enumerate(self.snakes):
            if not s.alive: continue
            if i in died:
                s.alive = False; continue
            s.turns_alive += 1
            nx, ny = new_heads[i]
            s.body.insert(0, (nx, ny))
            if (nx, ny) in food_set:
                s.health = START_HEALTH
                s.food_eaten += 1
                self.food = [f for f in self.food if f != (nx, ny)]
                food_set.discard((nx, ny))
            else:
                s.body.pop()

        # Phase 6: spawn mồi
        if len(self.food) < 1 or self.rng.random() < 0.15:
            self._spawn_food_random()

        alive = sum(1 for s in self.snakes if s.alive)
        return alive > 1 and self.turn < MAX_TURNS

    @property
    def winner(self) -> Optional[int]:
        alive = [i for i, s in enumerate(self.snakes) if s.alive]
        return alive[0] if len(alive) == 1 else None

    @property
    def is_over(self) -> bool:
        return sum(1 for s in self.snakes if s.alive) <= 1 or self.turn >= MAX_TURNS


# ── Reference bots ────────────────────────────────────────────────────────────

class BotBase:
    name: str = "base"
    is_rl: bool = False

    def choose(self, gs: dict) -> str:
        raise NotImplementedError

    def _safe_moves(self, gs: dict) -> List[str]:
        board = gs["board"]
        head  = gs["you"]["head"]
        W, H  = board["width"], board["height"]
        body_set = {(seg["x"], seg["y"]) for sn in board["snakes"] for seg in sn["body"]}
        return [d for d in DIRS
                if 0 <= head["x"] + BS_DX[d] < W
                and 0 <= head["y"] + BS_DY[d] < H
                and (head["x"]+BS_DX[d], head["y"]+BS_DY[d]) not in body_set]


class RandomBot(BotBase):
    name = "random"

    def choose(self, gs: dict) -> str:
        safe = self._safe_moves(gs)
        return random.choice(safe) if safe else random.choice(DIRS)


class HungryBot(BotBase):
    """BFS đến mồi gần nhất."""
    name = "hungry"

    def choose(self, gs: dict) -> str:
        board = gs["board"]
        head  = gs["you"]["head"]
        W, H  = board["width"], board["height"]
        body_set = {(s["x"], s["y"]) for sn in board["snakes"] for s in sn["body"]}
        food_set = {(f["x"], f["y"]) for f in board["food"]}

        def safe_cell(x, y):
            return 0 <= x < W and 0 <= y < H and (x, y) not in body_set

        visited = {(head["x"], head["y"]): None}
        q = deque([(head["x"], head["y"], None)])
        while q:
            x, y, first = q.popleft()
            if (x, y) in food_set:
                if first: return first
                break
            for d in DIRS:
                nx, ny = x + BS_DX[d], y + BS_DY[d]
                if (nx, ny) not in visited and safe_cell(nx, ny):
                    visited[(nx, ny)] = d
                    q.append((nx, ny, first if first else d))

        safe = self._safe_moves(gs)
        return random.choice(safe) if safe else random.choice(DIRS)


class DefensiveBot(BotBase):
    """Tối đa flood-fill space — giống heuristic_move trong vd5_dqn.cpp."""
    name = "defensive"

    def choose(self, gs: dict) -> str:
        board = gs["board"]
        head  = gs["you"]["head"]
        W, H  = board["width"], board["height"]
        body_set = {(s["x"], s["y"]) for sn in board["snakes"] for s in sn["body"]}
        food_set = {(f["x"], f["y"]) for f in board["food"]}

        def flood_bs(sx, sy):
            if (sx, sy) in body_set or not (0 <= sx < W and 0 <= sy < H):
                return 0
            seen = {(sx, sy)}; q = deque([(sx, sy)]); cnt = 0
            while q and cnt < 60:
                x, y = q.popleft(); cnt += 1
                for d in DIRS:
                    nx, ny = x + BS_DX[d], y + BS_DY[d]
                    if (nx, ny) not in seen and 0 <= nx < W and 0 <= ny < H \
                            and (nx, ny) not in body_set:
                        seen.add((nx, ny)); q.append((nx, ny))
            return cnt

        best_d, best_score = None, -1
        for d in DIRS:
            nx, ny = head["x"] + BS_DX[d], head["y"] + BS_DY[d]
            if 0 <= nx < W and 0 <= ny < H and (nx, ny) not in body_set:
                # Score: space - 2×food_distance (như heuristic trong C++)
                fd = min((abs(nx-f[0]) + abs(ny-f[1]) for f in food_set), default=0)
                score = flood_bs(nx, ny) - 2 * fd
                if score > best_score:
                    best_score = score; best_d = d

        return best_d if best_d else (random.choice(self._safe_moves(gs))
                                       if self._safe_moves(gs) else random.choice(DIRS))


class TailBot(BotBase):
    """
    Đuổi theo đuôi chính mình — space-filling strategy.
    Hiệu quả trên board nhỏ, baseline khó đánh bại về survival.
    """
    name = "tail"

    def choose(self, gs: dict) -> str:
        board = gs["board"]
        you   = gs["you"]
        head  = you["head"]
        body  = you["body"]
        tail  = body[-1]
        W, H  = board["width"], board["height"]
        body_set = {(s["x"], s["y"]) for sn in board["snakes"] for s in sn["body"]}

        # BFS đến đuôi mình
        target = (tail["x"], tail["y"])
        visited = {(head["x"], head["y"]): None}
        q = deque([(head["x"], head["y"], None)])
        found = None
        while q:
            x, y, first = q.popleft()
            if (x, y) == target:
                found = first; break
            for d in DIRS:
                nx, ny = x + BS_DX[d], y + BS_DY[d]
                if (nx, ny) not in visited and 0 <= nx < W and 0 <= ny < H \
                        and (nx, ny) not in body_set:
                    visited[(nx, ny)] = d
                    q.append((nx, ny, first if first else d))

        if found: return found
        safe = self._safe_moves(gs)
        return random.choice(safe) if safe else random.choice(DIRS)


class RLBot(BotBase):
    """RL agent — hỗ trợ cả VD5DQN01 (cũ) và SNKEVO1 (.evo) models."""
    is_rl = True

    def __init__(self, model_path: str, label: Optional[str] = None):
        self.model = _load_model(model_path, label=label or os.path.basename(model_path))
        self.name  = label or os.path.basename(model_path)

    def choose(self, gs: dict) -> str:
        board    = gs["board"]
        you      = gs["you"]
        W, H     = board["width"], board["height"]
        head     = you["head"]
        body     = you["body"]
        tail     = body[-1]
        health   = you.get("health", 100)
        turn     = gs.get("turn", 0)
        just_ate = len(body) >= 2 and body[-1] == body[-2]
        you_id   = you.get("id", "")

        grid = [[0] * W for _ in range(H)]
        for f in board["food"]:
            r = (H-1) - f["y"]; c = f["x"]
            if 0 <= r < H and 0 <= c < W: grid[r][c] = 2
        for sn in board["snakes"]:
            for seg in sn["body"]:
                r = (H-1) - seg["y"]; c = seg["x"]
                if 0 <= r < H and 0 <= c < W: grid[r][c] = 1

        hr = (H-1) - head["y"]; hc = head["x"]
        tr = (H-1) - tail["y"]; tc = tail["x"]
        if just_ate: tr, tc = -1, -1

        # Collect enemy heads
        enemy_heads = []
        for sn in board["snakes"]:
            if sn.get("id", "") == you_id:
                continue
            eh   = sn["head"]
            ehr  = (H-1) - eh["y"]
            ehc  = eh["x"]
            elen = sn.get("length", len(sn.get("body", [])))
            enemy_heads.append((ehr, ehc, elen))

        state  = encode_state_48(grid, H, W, hr, hc, tr, tc, len(body),
                                 health=health, enemy_heads=enemy_heads, turn=turn)
        best_a, q_vals = self.model.forward(state)

        def blocked(r, c):
            if r < 0 or r >= H or c < 0 or c >= W: return True
            if grid[r][c] == 1 and not (r == tr and c == tc): return True
            return False

        safe = [i for i in range(N_ACTIONS) if not blocked(hr + DR[i], hc + DC[i])]
        if not safe:           return DIRS[best_a]
        if best_a in safe:     return DIRS[best_a]
        return DIRS[max(safe, key=lambda i: q_vals[i])]


# ── ELO ───────────────────────────────────────────────────────────────────────

def elo_update(ra: float, rb: float, score_a: float, K: float = 32.0) -> Tuple[float, float]:
    ea = 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))
    return ra + K * (score_a - ea), rb + K * ((1.0 - score_a) - (1.0 - ea))


# ── Game runner ───────────────────────────────────────────────────────────────

@dataclass
class GameResult:
    winner_idx:  Optional[int]
    turns:       int
    food_eaten:  List[int]
    kills:       List[int]
    turns_alive: List[int]
    timeout:     bool


def run_one_game(bots: List[BotBase], board_w: int, board_h: int,
                 seed: Optional[int] = None) -> GameResult:
    game = BattlesnakeGame(board_w, board_h, len(bots), seed=seed)
    while not game.is_over:
        moves = []
        for i, bot in enumerate(bots):
            if not game.snakes[i].alive:
                moves.append("up"); continue
            try:
                gs = game.get_state(i)
                mv = bot.choose(gs)
            except Exception:
                mv = "up"
            moves.append(mv)
        game.step(moves)

    return GameResult(
        winner_idx  = game.winner,
        turns       = game.turn,
        food_eaten  = [s.food_eaten for s in game.snakes],
        kills       = [s.kills for s in game.snakes],
        turns_alive = [s.turns_alive for s in game.snakes],
        timeout     = game.turn >= MAX_TURNS,
    )


# ── Tournament ────────────────────────────────────────────────────────────────

def run_tournament(bots: List[BotBase], n_games: int,
                   board_w: int = 11, board_h: int = 11,
                   verbose: bool = True) -> dict:
    n       = len(bots)
    wins    = [0] * n
    draws   = [0] * n
    total_food  = [0.0] * n
    total_kills = [0.0] * n
    total_turns = [0.0] * n
    total_alive = [0] * n   # số game sống sót (không phải thắng)
    elo     = [1200.0] * n
    t0      = time.time()

    for g in range(n_games):
        # Rotate positions để tránh bias vị trí bắt đầu
        order = list(range(n)); random.shuffle(order)
        shuffled = [bots[order[i]] for i in range(n)]

        result = run_one_game(shuffled, board_w, board_h, seed=g)

        # Map kết quả về original bot index
        for local_i, orig_i in enumerate(order):
            total_food[orig_i]  += result.food_eaten[local_i]
            total_kills[orig_i] += result.kills[local_i]
            total_turns[orig_i] += result.turns_alive[local_i]

        if result.winner_idx is not None:
            orig_win = order[result.winner_idx]
            wins[orig_win] += 1
            total_alive[orig_win] += 1
            # ELO: winner vs mỗi kẻ thua
            for orig_i in [order[k] for k in range(n) if k != result.winner_idx]:
                elo[orig_win], elo[orig_i] = elo_update(elo[orig_win], elo[orig_i], 1.0)
        else:
            # Timeout: draw
            for i in range(n): draws[i] += 1
            # Các rắn còn sống khi timeout được tính là survived
            for local_i, orig_i in enumerate(order):
                # sống đến cuối = turns_alive == game turns
                if result.turns_alive[local_i] == result.turns:
                    total_alive[orig_i] += 1
            for a in range(n):
                for b in range(a+1, n):
                    elo[a], elo[b] = elo_update(elo[a], elo[b], 0.5)

        if verbose and (g + 1) % max(1, n_games // 20) == 0:
            pct = (g + 1) / n_games * 100
            print(f"  {pct:5.1f}%  game {g+1}/{n_games}", end="\r", flush=True)

    if verbose:
        print()

    losses = [n_games - wins[i] - draws[i] for i in range(n)]
    return {
        "n_games":      n_games,
        "board":        f"{board_w}x{board_h}",
        "bots":         [b.name for b in bots],
        "is_rl":        [b.is_rl for b in bots],
        "wins":         wins,
        "draws":        draws,
        "losses":       losses,
        "survived":     total_alive,
        "win_rate_pct": [wins[i] / n_games * 100 for i in range(n)],
        "survive_pct":  [total_alive[i] / n_games * 100 for i in range(n)],
        "avg_food":     [total_food[i] / n_games for i in range(n)],
        "avg_kills":    [total_kills[i] / n_games for i in range(n)],
        "avg_turns":    [total_turns[i] / n_games for i in range(n)],
        "elo":          [round(e, 1) for e in elo],
        "elapsed_s":    round(time.time() - t0, 2),
    }


# ── Báo cáo ───────────────────────────────────────────────────────────────────

def print_report(stats: dict):
    n     = len(stats["bots"])
    games = stats["n_games"]
    sep   = "─" * 76

    print()
    print("╔" + "═" * 74 + "╗")
    print(f"║  BATTLESNAKE ARENA — {stats['board']} — {games} games"
          + " " * (74 - len(f"  BATTLESNAKE ARENA — {stats['board']} — {games} games") - 1) + "║")
    print("╠" + "═" * 74 + "╣")
    hdr = (f"  {'Bot':<18} {'W':>5} {'D':>5} {'L':>5} "
           f"{'WR%':>6} {'Surv%':>6} {'ELO':>6} "
           f"{'Food':>5} {'Kills':>5} {'Turns':>6}")
    print("║" + hdr + " " * (74 - len(hdr)) + "║")
    print("║  " + sep[2:] + " ║")
    for i in range(n):
        mark = " ◀RL" if stats["is_rl"][i] else "    "
        row = (f"  {stats['bots'][i]:<18} "
               f"{stats['wins'][i]:>5} "
               f"{stats['draws'][i]:>5} "
               f"{stats['losses'][i]:>5} "
               f"{stats['win_rate_pct'][i]:>5.1f}% "
               f"{stats['survive_pct'][i]:>5.1f}% "
               f"{stats['elo'][i]:>6.0f} "
               f"{stats['avg_food'][i]:>5.2f} "
               f"{stats['avg_kills'][i]:>5.3f} "
               f"{stats['avg_turns'][i]:>6.1f}{mark}")
        print("║" + row + " " * max(0, 74 - len(row)) + "║")
    print("╠" + "═" * 74 + "╣")
    ms_per_game = stats["elapsed_s"] / games * 1000
    footer = f"  Elapsed: {stats['elapsed_s']:.1f}s  ({ms_per_game:.1f}ms/game)"
    print("║" + footer + " " * (74 - len(footer)) + "║")
    print("╚" + "═" * 74 + "╝")
    print()


# ── CLI ───────────────────────────────────────────────────────────────────────

BOT_REGISTRY = {
    "random":    lambda: RandomBot(),
    "hungry":    lambda: HungryBot(),
    "defensive": lambda: DefensiveBot(),
    "tail":      lambda: TailBot(),
}


def main():
    parser = argparse.ArgumentParser(
        description="Battlesnake Arena — VD5 RL vs Reference Bots (chuẩn quốc tế)")
    parser.add_argument("--model", default="models/agent_a.bin",
                        help="VD5DQN01 model (default: models/agent_a.bin)")
    parser.add_argument("--models", nargs="+", metavar="MODEL",
                        help="So sánh nhiều model RL (thay thế --model)")
    parser.add_argument("--games",     type=int, default=200)
    parser.add_argument("--board",     type=int, default=11,
                        help="Kích thước board (default 11 → 11×11)")
    parser.add_argument("--n_snakes",  type=int, default=4,
                        help="Số rắn mỗi game (default 4)")
    parser.add_argument("--opponents", nargs="+",
                        default=["hungry", "defensive", "random"],
                        choices=list(BOT_REGISTRY.keys()),
                        help="Loại bot đối thủ")
    parser.add_argument("--seed",  type=int, default=42)
    parser.add_argument("--json",  action="store_true",
                        help="Xuất kết quả JSON ra stdout")
    args = parser.parse_args()

    random.seed(args.seed)

    # Xây dựng danh sách bot
    bots: List[BotBase] = []

    if args.models:
        for m in args.models:
            if not os.path.exists(m):
                print(f"[ERR] Model không tồn tại: {m}"); sys.exit(1)
            label = "RL_" + os.path.splitext(os.path.basename(m))[0]
            bots.append(RLBot(m, label=label))
    else:
        if not os.path.exists(args.model):
            print(f"[ERR] Model không tồn tại: {args.model}"); sys.exit(1)
        bots.append(RLBot(args.model, label="RL"))

    n_opp_slots = max(0, args.n_snakes - len(bots))
    for name in (args.opponents * 10)[:n_opp_slots]:
        bots.append(BOT_REGISTRY[name]())

    while len(bots) < args.n_snakes:
        bots.append(RandomBot())

    bots = bots[:args.n_snakes]

    if not args.json:
        print(f"[VD5 Battlesnake Arena]")
        print(f"  Board     : {args.board}×{args.board}")
        print(f"  Games     : {args.games}")
        print(f"  Bots      : {[b.name for b in bots]}")
        print()

    stats = run_tournament(bots, args.games,
                            board_w=args.board, board_h=args.board,
                            verbose=not args.json)

    if args.json:
        print(json.dumps(stats, indent=2))
    else:
        print_report(stats)


if __name__ == "__main__":
    main()
