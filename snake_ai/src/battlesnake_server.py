#!/usr/bin/env python3
"""
Battlesnake HTTP Server — VD5 / Snake Evo RL Agent
Implements Battlesnake API v1 (https://docs.battlesnake.com/api)

Hỗ trợ 2 format model:
  • SNKEVO1  — snake_evo .evo files (A2C/PPO, 48-dim state)
  • VD5DQN01 — old DQN binary format (backward compat)

STATE_DIM=48 khớp hoàn toàn encode_state_for() trong snake_evo.cpp.

Usage:
  pip install flask
  python battlesnake_server.py --model models/best.evo --port 8000
  python battlesnake_server.py --model models/agent_a.bin --port 8000

  # Expose ra internet:
  ngrok http 8000
"""

from __future__ import annotations
import struct, json, random, os, sys, math
from collections import deque
from typing import List, Tuple, Optional

try:
    from flask import Flask, request, jsonify
except ImportError:
    print("[ERR] Flask chưa cài: pip install flask")
    sys.exit(1)

app = Flask(__name__)

from tail_chaser import tail_bp  # noqa: E402
app.register_blueprint(tail_bp)

# ── Appearance ────────────────────────────────────────────────────────────────
SNAKE_COLOR   = "#FF6B00"
SNAKE_HEAD    = "default"
SNAKE_TAIL    = "default"
SNAKE_VERSION = "snake-evo-v2"

# ── Canonical encoding constants — khớp snake_evo.cpp ────────────────────────
BOARD_SZ  = 20     # normalize bằng training board size
FF_CAP    = 40     # flood-fill cap
STATE_DIM = 48     # canonical 48-dim state
N_ACTIONS = 4

# UDLR delta (internal coords: row 0=top, col 0=left)
DR = [-1, 1, 0, 0]
DC = [0, 0, -1, 1]
# action index → Battlesnake direction string
ACTION_STR = ["up", "down", "left", "right"]


# ── Pure-Python flood-fill (BFS) ──────────────────────────────────────────────

def flood_fill(board: List[List[int]], sr: int, sc: int,
               tr: int, tc: int, H: int, W: int) -> int:
    """BFS flood-fill từ (sr,sc); tail (tr,tc) không chặn. Cap FF_CAP."""
    def blocked(r: int, c: int) -> bool:
        if r < 0 or r >= H or c < 0 or c >= W:
            return True
        if board[r][c] == 1 and not (r == tr and c == tc):
            return True
        return False

    if blocked(sr, sc):
        return 0
    vis = {(sr, sc)}
    q   = deque([(sr, sc)])
    cnt = 0
    while q and cnt < FF_CAP:
        r, c = q.popleft()
        cnt += 1
        for i in range(4):
            nr, nc = r + DR[i], c + DC[i]
            if (nr, nc) not in vis and not blocked(nr, nc):
                vis.add((nr, nc))
                q.append((nr, nc))
    return cnt


# ── Canonical 48-dim encoder — khớp encode_state_for() trong snake_evo.cpp ───

def encode_state_48(
    board: List[List[int]], H: int, W: int,
    hr: int, hc: int, tr: int, tc: int, length: int,
    health: int = 100,
    enemy_heads: Optional[List[Tuple[int, int, int]]] = None,
    turn: int = 0,
) -> List[float]:
    """
    Mã hoá state 48 chiều khớp encode_state_for() trong snake_evo.cpp.

    board[r][c]: 0=empty, 1=body, 2=food.
    Coord nội bộ: row 0=top, UDLR = row±1/col±1.

    Layout:
      dims 0-3:   danger UDLR
      dims 4-9:   food direction (4 flags) + distance dr/dc
      dims 10-13: flood-fill space UDLR (normalized /FF_CAP)
      dim 14:     my_len / BOARD_SZ²
      dims 15-19: nearest enemy (dr, dc, dist, len/BOARD², len_ratio)
      dim 20:     adjacent enemy flag
      dims 21-24: dangerous move UDLR (larger enemy adjacent to that cell)
      dim 25:     fraction enemies alive / 11
      dim 26:     health / 100  (thay starvation signal)
      dims 27-34: 2nd nearest enemy × 4 (dist, dr, dc, len_ratio)
                  3rd nearest enemy × 4 (dist, dr, dc, len_ratio)
      dims 35-38: food competition UDLR
      dims 39-42: deep space lookahead UDLR (flood from 2 cells away)
      dim 43:     total board occupation (bodies/total_cells)
      dim 44:     my_len / avg_enemy_len
      dim 45:     food density (food_count / total_cells)
      dim 46:     game_progress (turn / 500)
      dim 47:     head-to-tail distance (manhattan / (BOARD_SZ*2))
    """
    if enemy_heads is None:
        enemy_heads = []

    def blocked(r: int, c: int) -> bool:
        if r < 0 or r >= H or c < 0 or c >= W:
            return True
        if board[r][c] == 1 and not (r == tr and c == tc):
            return True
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
                    best_d = d
                    fr, fc = r, c

    # dims 4-7: food direction flags UDLR
    s[4] = 1.0 if fr < hr else 0.0
    s[5] = 1.0 if fr > hr else 0.0
    s[6] = 1.0 if fc < hc else 0.0
    s[7] = 1.0 if fc > hc else 0.0

    # dims 8-9: food distance dr/dc (normalized)
    s[8] = abs(fr - hr) / BOARD_SZ
    s[9] = abs(fc - hc) / BOARD_SZ

    # dims 10-13: flood-fill space UDLR
    for i in range(4):
        nr, nc = hr + DR[i], hc + DC[i]
        s[10 + i] = (0.0 if blocked(nr, nc)
                     else flood_fill(board, nr, nc, tr, tc, H, W) / FF_CAP)

    # dim 14: my_len / BOARD_SZ²
    s[14] = length / (BOARD_SZ * BOARD_SZ)

    # dims 15-19: nearest enemy info
    n_enemies = len(enemy_heads)
    # Sort by distance
    if enemy_heads:
        sorted_enemies = sorted(
            enemy_heads,
            key=lambda e: abs(e[0] - hr) + abs(e[1] - hc)
        )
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
        s[17] = 1.0   # max distance when no enemy
        s[18] = s[19] = 0.0

    # dim 20: any enemy head adjacent
    s[20] = 0.0
    for ehr, ehc, _ in enemy_heads:
        if abs(ehr - hr) + abs(ehc - hc) == 1:
            s[20] = 1.0
            break

    # dims 21-24: dangerous move UDLR (larger enemy adjacent to that cell)
    for i in range(4):
        nr, nc = hr + DR[i], hc + DC[i]
        s[21 + i] = 0.0
        for ehr, ehc, elen in enemy_heads:
            if abs(ehr - nr) + abs(ehc - nc) <= 1 and elen >= length:
                s[21 + i] = 1.0
                break

    # dim 25: fraction enemies alive
    s[25] = n_enemies / 11.0

    # dim 26: health / 100 (starvation signal)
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
            s[base]     = 1.0
            s[base + 1] = 0.0
            s[base + 2] = 0.0
            s[base + 3] = 0.0

    # dims 35-38: food competition UDLR
    # 1.0 if an enemy head is closer to the nearest food in that direction
    for i in range(4):
        nr, nc = hr + DR[i], hc + DC[i]
        if blocked(nr, nc):
            s[35 + i] = 0.0
            continue
        my_dist = abs(fr - nr) + abs(fc - nc)
        competition = 0.0
        for ehr, ehc, _ in enemy_heads:
            if abs(ehr - fr) + abs(ehc - fc) < my_dist:
                competition = 1.0
                break
        s[35 + i] = competition

    # dims 39-42: deep space lookahead (flood from 2 cells ahead)
    for i in range(4):
        nr, nc = hr + DR[i], hc + DC[i]
        if blocked(nr, nc):
            s[39 + i] = 0.0
            continue
        nr2, nc2 = nr + DR[i], nc + DC[i]
        if blocked(nr2, nc2):
            s[39 + i] = flood_fill(board, nr, nc, tr, tc, H, W) / FF_CAP
        else:
            s[39 + i] = flood_fill(board, nr2, nc2, tr, tc, H, W) / FF_CAP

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


# ── SNKEVO1 model (snake_evo .evo format) ─────────────────────────────────────

class EvoModel:
    """
    Load và chạy file model SNKEVO1 (snake_evo .evo format).

    Binary layout (little-endian):
      Bytes 0-7:   magic "SNKEVO1\x00"
      Bytes 8-11:  net magic "EVO1"
      Then 4 DenseLayer blocks (enc1, enc2, policy_head, value_head):
        Each block: in_dim(4B) + out_dim(4B) + W(in*out*4B) + b(out*4B)
      After 4th block: WorldModel (skipped for inference)
      Then: lr(4B), gamma(4B), entropy_coef(4B), value_coef(4B), elo(4B), ...

    Chỉ cần enc1 + enc2 + policy_head để inference:
      state → enc1 → ReLU → enc2 → ReLU → policy_head → softmax → action
    """

    def __init__(self, path: str):
        self.path      = path
        self.net_layers = []  # enc1, enc2, policy_head
        self.state_dim = STATE_DIM
        self._load(path)
        dims = "→".join(str(l[0]) for l in self.net_layers) + f"→{self.net_layers[-1][1]}"
        total_params = sum(d * o + o for d, o, _, _ in self.net_layers)
        print(f"  [SNKEVO1] arch: {dims}  params: {total_params:,}")

    def _read_dense_layer(self, f) -> Tuple[int, int, list, list]:
        """Read one DenseLayer: in_dim, out_dim, W, b."""
        in_d, out_d = struct.unpack("<ii", f.read(8))
        nw = in_d * out_d
        W  = list(struct.unpack(f"<{nw}f",    f.read(nw * 4)))
        b  = list(struct.unpack(f"<{out_d}f", f.read(out_d * 4)))
        return in_d, out_d, W, b

    def _load(self, path: str):
        with open(path, "rb") as f:
            # Outer magic
            magic = f.read(8)
            if magic[:7] != b"SNKEVO1":
                raise ValueError(f"Model không hợp lệ (magic={magic!r}): {path}")

            # Net magic
            net_magic = f.read(4)
            if net_magic != b"EVO1":
                raise ValueError(f"Net magic không hợp lệ ({net_magic!r}): {path}")

            # Read 4 DenseLayer: enc1, enc2, policy_head, value_head
            enc1  = self._read_dense_layer(f)
            enc2  = self._read_dense_layer(f)
            phd   = self._read_dense_layer(f)  # policy_head
            # value_head không cần cho action selection
            # nhưng phải skip để parse đúng (không dùng skip vì file có thể dừng sớm)

            self.state_dim   = enc1[0]
            self.net_layers  = [enc1, enc2, phd]

    def forward(self, state: List[float]) -> Tuple[int, List[float]]:
        """Returns (best_action_idx, logits). ReLU trên hidden layers."""
        x = list(state[:self.state_dim])
        for idx, (in_d, out_d, W, b) in enumerate(self.net_layers):
            y = list(b)
            for o in range(out_d):
                base = o * in_d
                acc  = 0.0
                for i in range(in_d):
                    acc += W[base + i] * x[i]
                y[o] += acc
            # ReLU on hidden layers, identity on last (policy logits)
            x = [max(0.0, v) for v in y] if idx < len(self.net_layers) - 1 else y
        best_a = max(range(len(x)), key=lambda i: x[i])
        return best_a, x


# ── VD5DQN01 model (old format, backward compat) ─────────────────────────────

class VD5Model:
    """
    Load và chạy file model VD5DQN01 (3-layer MLP, old format).
    Format: magic(8B) + [in_dim(4B) out_dim(4B) W(nw*4B) b(nd*4B)] × 3
    Note: trained with STATE_DIM=15, nhưng ta pad state 48-dim về 15 đầu tiên.
    """

    def __init__(self, path: str):
        self.path   = path
        self.layers = self._load(path)
        in_d        = self.layers[0][0]
        hid         = self.layers[0][1]
        out_d       = self.layers[2][1]
        print(f"  [VD5DQN01] arch: {in_d}→{hid}→{hid}→{out_d}  "
              f"params: {sum(d*o + o for d,o,_,_ in self.layers):,}")
        self.state_dim = in_d

    def _load(self, path: str) -> List[Tuple]:
        with open(path, "rb") as f:
            if f.read(8) != b"VD5DQN01":
                raise ValueError(f"Model không hợp lệ: {path}")
            layers = []
            for _ in range(3):
                in_d, out_d = struct.unpack("<ii", f.read(8))
                nw = in_d * out_d
                W  = list(struct.unpack(f"<{nw}f",    f.read(nw * 4)))
                b  = list(struct.unpack(f"<{out_d}f", f.read(out_d * 4)))
                layers.append((in_d, out_d, W, b))
        return layers

    def forward(self, state: List[float]) -> Tuple[int, List[float]]:
        """Returns (best_action_idx, q_values). Chỉ dùng state[:state_dim]."""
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
        best_a = max(range(len(x)), key=lambda i: x[i])
        return best_a, x


def load_model(path: str):
    """Auto-detect format và load model."""
    with open(path, "rb") as f:
        magic = f.read(8)
    if magic == b"SNKEVO1\x00":
        return EvoModel(path)
    elif magic == b"VD5DQN01":
        return VD5Model(path)
    else:
        raise ValueError(f"Unknown model format (magic={magic!r}): {path}")


MODEL = None


# ── Game state parsing ────────────────────────────────────────────────────────

def parse_gamestate(gs: dict):
    """
    Parse Battlesnake JSON → internal board + enemy info.
    Battlesnake: (0,0)=bottom-left, x=col, y=row tăng lên.
    Internal:    row 0=top, r=(H-1)-y, c=x.

    Returns: (grid, H, W, hr, hc, tr, tc, length, health, enemy_heads, turn)
    """
    board_gs = gs["board"]
    you      = gs["you"]
    W = board_gs["width"]
    H = board_gs["height"]
    turn = gs.get("turn", 0)

    grid = [[0] * W for _ in range(H)]

    for f in board_gs["food"]:
        r = (H - 1) - f["y"]
        c = f["x"]
        if 0 <= r < H and 0 <= c < W:
            grid[r][c] = 2

    you_id = you.get("id", "")
    for sn in board_gs["snakes"]:
        for seg in sn["body"]:
            r = (H - 1) - seg["y"]
            c = seg["x"]
            if 0 <= r < H and 0 <= c < W:
                grid[r][c] = 1

    head   = you["head"]
    body   = you["body"]
    health = you.get("health", 100)
    hr     = (H - 1) - head["y"]
    hc     = head["x"]
    tail   = body[-1]
    tr     = (H - 1) - tail["y"]
    tc     = tail["x"]

    # Tail không vacate nếu rắn vừa ăn (body[-1] == body[-2])
    just_ate = len(body) >= 2 and body[-1] == body[-2]
    if just_ate:
        tr, tc = -1, -1

    # Collect enemy heads
    enemy_heads = []
    for sn in board_gs["snakes"]:
        if sn.get("id", "") == you_id:
            continue
        eh = sn["head"]
        ehr = (H - 1) - eh["y"]
        ehc = eh["x"]
        elen = sn.get("length", len(sn.get("body", [])))
        enemy_heads.append((ehr, ehc, elen))

    return grid, H, W, hr, hc, tr, tc, len(body), health, enemy_heads, turn


# ── Safety filter ─────────────────────────────────────────────────────────────

BS_DELTA = [(0, 1), (0, -1), (-1, 0), (1, 0)]  # up, down, left, right (x,y)


def occupied_next(gs):
    """Ô bị chiếm ở lượt kế. Đuôi MỌI rắn rút đi, trừ khi đuôi đang chồng."""
    occ = set()
    for sn in gs["board"]["snakes"]:
        body = [(p["x"], p["y"]) for p in sn["body"]]
        occ.update(body)
        if len(body) >= 2 and body[-1] != body[-2]:
            occ.discard(body[-1])
    return occ


def area_from(start, occ, W, H, cap):
    """BFS đếm số ô đi tới được từ start, dừng ở cap."""
    seen = {start}
    q = deque([start])
    while q and len(seen) < cap:
        x, y = q.popleft()
        for dx, dy in BS_DELTA:
            n = (x + dx, y + dy)
            if 0 <= n[0] < W and 0 <= n[1] < H and n not in occ and n not in seen:
                seen.add(n)
                q.append(n)
    return len(seen)


def allowed_actions(gs):
    """Chỉ loại nước CHẮC CHẾT: tường, thân, và ngõ cụt không đủ chỗ cho thân."""
    W, H = gs["board"]["width"], gs["board"]["height"]
    you = gs["you"]
    hx, hy = you["head"]["x"], you["head"]["y"]
    length = you.get("length", len(you["body"]))
    occ = occupied_next(gs)
    safe, area = [], {}
    for i, (dx, dy) in enumerate(BS_DELTA):
        c = (hx + dx, hy + dy)
        if 0 <= c[0] < W and 0 <= c[1] < H and c not in occ:
            safe.append(i)
            area[i] = area_from(c, occ, W, H, cap=2 * length)
    if not safe:
        return [], area
    roomy = [i for i in safe if area[i] >= length]
    if roomy:
        return roomy, area
    best = max(area[i] for i in safe)
    return [i for i in safe if area[i] == best], area


# ── Flask routes ──────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return jsonify({
        "apiversion": "1",
        "author":     "vandoanh1999",
        "color":      SNAKE_COLOR,
        "head":       SNAKE_HEAD,
        "tail":       SNAKE_TAIL,
        "version":    SNAKE_VERSION,
    })


@app.route("/start", methods=["POST"])
def start():
    return jsonify({})


@app.route("/move", methods=["POST"])
def move():
    gs = request.get_json(force=True)
    grid, H, W, hr, hc, tr, tc, length, health, enemy_heads, turn = parse_gamestate(gs)

    allowed, area = allowed_actions(gs)

    if MODEL is None:
        # Fallback heuristic: pick allowed move với area lớn nhất
        if not allowed:
            return jsonify({"move": "up", "shout": "trapped!"})
        best = max(allowed, key=lambda i: area.get(i, 0))
        return jsonify({"move": ACTION_STR[best],
                        "shout": f"heuristic ok={len(allowed)}/4 area={area.get(best,0)}"})

    # Encode 48-dim state
    state = encode_state_48(
        grid, H, W, hr, hc, tr, tc, length,
        health=health,
        enemy_heads=enemy_heads,
        turn=turn,
    )

    best_a, q = MODEL.forward(state)

    # Ưu tiên action tốt nhất của model nếu nằm trong allowed
    if best_a in allowed:
        chosen = best_a
    elif allowed:
        chosen = max(allowed, key=lambda i: q[i])
    else:
        chosen = best_a  # all moves unsafe — let it die gracefully

    shout = f"Q={q[chosen]:.2f} ok={len(allowed)}/4 area={area.get(chosen,0)} h={health}"
    return jsonify({"move": ACTION_STR[chosen], "shout": shout})


@app.route("/end", methods=["POST"])
def end():
    data = request.get_json(force=True)
    turn = data.get("turn", "?")
    you  = data.get("you", {})
    h    = you.get("health", "?")
    app.logger.info(f"Game ended turn={turn} health={h}")
    return jsonify({})


# ── Auto-download model from GitHub Release if missing ───────────────────────

MODEL_RELEASE_URL = (
    "https://github.com/vandoanh1999/snake-ai"
    "/releases/latest/download/best.evo"
)

def _auto_download(path: str) -> bool:
    """Download model from GitHub Release. Returns True on success."""
    import urllib.request
    print(f"  Downloading model from GitHub Release → {path} ...")
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        urllib.request.urlretrieve(MODEL_RELEASE_URL, path)
        kb = os.path.getsize(path) // 1024
        print(f"  Downloaded {kb} KB OK")
        return True
    except Exception as e:
        print(f"  Download failed: {e}")
        return False


def init_model(model_path: str) -> None:
    global MODEL
    if not os.path.exists(model_path):
        if not _auto_download(model_path):
            print("  Running heuristic fallback (no model)")
            return
    try:
        MODEL = load_model(model_path)
        print(f"  Model loaded OK — {MODEL.__class__.__name__} state_dim={STATE_DIM}")
    except Exception as e:
        print(f"  Model load FAILED ({e}) — heuristic fallback")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Battlesnake HTTP Server")
    parser.add_argument("--model", default=os.environ.get("MODEL_PATH", "models/best.evo"))
    parser.add_argument("--port",  type=int,
                        default=int(os.environ.get("PORT", 8000)))
    parser.add_argument("--host",  default="0.0.0.0")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    print("[Snake Evo — Battlesnake Server]")
    print(f"  port={args.port}  model={args.model}  state_dim={STATE_DIM}")
    init_model(args.model)
    print(f"  Listening: http://{args.host}:{args.port}/")

    app.run(host=args.host, port=args.port,
            debug=args.debug, threaded=True)
