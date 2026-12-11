#!/usr/bin/env python3
"""
gen9_roundrobin.py — Round-robin nội bộ gen9 (agent_a..f) + CLAUDE bot thủ công.

1. Round-robin 15 cặp × 20 trận → tìm Zeta thật sự
2. CLAUDE phân thân: heuristic thông minh (flood-fill + aggression + hunger)
3. Arena 7 rắn: 6 gen9 + CLAUDE
"""
from __future__ import annotations
import os, sys, random, time, json, datetime
from collections import deque
from itertools import combinations
from typing import List, Optional, Tuple, Dict

sys.path.insert(0, os.path.dirname(__file__))
from battlesnake_arena import (
    BattlesnakeGame, VD5Model, RLBot, BotBase,
    BS_DX, BS_DY, DIRS, DR, DC, N_ACTIONS,
    run_one_game, run_tournament, print_report,
    MAX_TURNS,
)

BASE       = os.path.dirname(__file__)
LOGS_DIR   = os.path.join(BASE, "logs");   os.makedirs(LOGS_DIR,   exist_ok=True)
REPLAY_DIR = os.path.join(BASE, "replay"); os.makedirs(REPLAY_DIR, exist_ok=True)

GEN9_DIR   = os.path.join(BASE, "models", "gen9")
LETTERS    = list("abcdef")
NAMES_MAP  = dict(zip("abcdef", ["Alpha","Beta","Gamma","Delta","Echo","Zeta"]))

GEN9_PATHS = {l: os.path.join(GEN9_DIR, f"agent_{l}.bin") for l in LETTERS}

# ─────────────────────────────────────────────────────────────────────────────
# CLAUDE bot — phân thân heuristic
# ─────────────────────────────────────────────────────────────────────────────

class ClaudeBot(BotBase):
    """
    CLAUDE — multi-layer heuristic Battlesnake bot.

    Layer 1  Instant-death filter  : loại mọi nước đi vào tường / thân rắn
    Layer 2  Head-to-head risk     : penalize ô sát đầu rắn dài hơn / bằng
    Layer 3  Flood-fill space      : ưu tiên nước mở nhiều không gian nhất
    Layer 4  Food drive            : BFS đến mồi gần nhất khi hp < 50
                                     hoặc thân ngắn (len < 6)
    Layer 5  Aggression            : bonus khi tiến vào sát đầu rắn NGẮN hơn
                                     (cơ hội kill head-to-head)
    Layer 6  Tail-chase fallback   : đuổi đuôi mình khi no và an toàn
    """
    name = "CLAUDE"

    # ── helpers ──────────────────────────────────────────────────────────────

    @staticmethod
    def _body_set(board: dict, exclude_tails: bool = True) -> set:
        bs = set()
        for sn in board["snakes"]:
            body = sn["body"]
            end  = len(body) - 1 if exclude_tails else len(body)
            for i, seg in enumerate(body):
                if exclude_tails and i == len(body)-1: continue
                bs.add((seg["x"], seg["y"]))
        return bs

    @staticmethod
    def _flood(sx: int, sy: int, W: int, H: int,
               blocked: set, cap: int = 120) -> int:
        if (sx, sy) in blocked or not (0 <= sx < W and 0 <= sy < H):
            return 0
        seen = {(sx, sy)}; q = deque([(sx, sy)]); cnt = 0
        while q and cnt < cap:
            x, y = q.popleft(); cnt += 1
            for d in DIRS:
                nx, ny = x + BS_DX[d], y + BS_DY[d]
                if (nx, ny) not in seen and 0 <= nx < W and 0 <= ny < H \
                        and (nx, ny) not in blocked:
                    seen.add((nx, ny)); q.append((nx, ny))
        return cnt

    @staticmethod
    def _bfs_dist(sx: int, sy: int, tx: int, ty: int,
                  W: int, H: int, blocked: set) -> int:
        if (sx, sy) == (tx, ty): return 0
        q = deque([(sx, sy, 0)]); seen = {(sx, sy)}
        while q:
            x, y, d = q.popleft()
            for di in DIRS:
                nx, ny = x + BS_DX[di], y + BS_DY[di]
                if nx == tx and ny == ty: return d + 1
                if (nx, ny) not in seen and 0 <= nx < W and 0 <= ny < H \
                        and (nx, ny) not in blocked:
                    seen.add((nx, ny)); q.append((nx, ny, d + 1))
        return 10**6

    # ── main logic ───────────────────────────────────────────────────────────

    def choose(self, gs: dict) -> str:
        board  = gs["board"]
        you    = gs["you"]
        W, H   = board["width"], board["height"]
        head   = you["head"]
        hx, hy = head["x"], head["y"]
        my_len = you["length"]
        my_hp  = you["health"]

        body_set   = self._body_set(board, exclude_tails=True)
        body_set_full = self._body_set(board, exclude_tails=False)
        food_list  = [(f["x"], f["y"]) for f in board["food"]]
        enemies    = [sn for sn in board["snakes"] if sn["id"] != you["id"]]

        # ── Layer 1: safe moves (wall + body) ────────────────────────────────
        safe = []
        for d in DIRS:
            nx, ny = hx + BS_DX[d], hy + BS_DY[d]
            if 0 <= nx < W and 0 <= ny < H and (nx, ny) not in body_set:
                safe.append(d)

        if not safe:
            return DIRS[0]  # trapped — nước đi nào cũng chết

        # ── Collect enemy heads + their lengths ──────────────────────────────
        enemy_heads: Dict[Tuple[int,int], int] = {}
        for en in enemies:
            ex, ey = en["head"]["x"], en["head"]["y"]
            enemy_heads[(ex, ey)] = en["length"]

        # ── Precompute adjacent cells of each enemy head (head-to-head zone) ─
        h2h_danger: set = set()   # ô có thể xảy ra head-to-head với rắn >= mình
        h2h_kill:   set = set()   # ô head-to-head với rắn NGẮN HƠN (cơ hội kill)
        for (ex, ey), elen in enemy_heads.items():
            for d in DIRS:
                ax, ay = ex + BS_DX[d], ey + BS_DY[d]
                if elen >= my_len:
                    h2h_danger.add((ax, ay))
                else:
                    h2h_kill.add((ax, ay))

        # ── Filter: loại nước đi đi vào h2h_danger nếu còn lựa chọn khác ───
        safe_no_danger = [d for d in safe
                          if (hx + BS_DX[d], hy + BS_DY[d]) not in h2h_danger]
        effective_safe = safe_no_danger if safe_no_danger else safe

        # ── Score mỗi nước đi an toàn ─────────────────────────────────────
        # 1. flood-fill space (weight 10)
        # 2. BFS đến mồi gần nhất (weight: 20 khi đói, 5 khi no)
        # 3. head-to-head kill bonus (weight 8)
        # 4. h2h danger penalty nếu không lọc được (weight -50)
        # 5. tail-chase bonus khi no và thân đủ dài (weight 3)

        food_weight = 20 if (my_hp < 50 or my_len < 6) else 5
        tail        = you["body"][-1]
        tx, ty      = tail["x"], tail["y"]

        scores: Dict[str, float] = {}
        for d in effective_safe:
            nx, ny = hx + BS_DX[d], hy + BS_DY[d]

            # Layer 3: flood fill
            blocked_ff = body_set - {(tx, ty)}  # đuôi sẽ vacate
            ff  = self._flood(nx, ny, W, H, blocked_ff)
            sc  = ff * 10.0

            # Layer 4: food drive
            if food_list:
                fd = min(abs(nx-fx) + abs(ny-fy) for fx, fy in food_list)
                sc += (W + H - fd) * food_weight

            # Layer 5: aggression — kill opportunity
            if (nx, ny) in h2h_kill:
                sc += 8.0 * (W + H)

            # Penalty nếu ô này vẫn trong danger zone (xảy ra khi tất cả safe đều nguy hiểm)
            if (nx, ny) in h2h_danger:
                sc -= 50.0 * (W + H)

            # Layer 6: tail chase khi no
            if my_hp >= 50 and my_len >= 6:
                td = self._bfs_dist(nx, ny, tx, ty, W, H, body_set - {(tx, ty)})
                if td < 10**6:
                    sc += max(0, 20 - td) * 3.0

            scores[d] = sc

        return max(scores, key=scores.get)


# ─────────────────────────────────────────────────────────────────────────────
# Round-robin: tất cả cặp 1v1
# ─────────────────────────────────────────────────────────────────────────────

def run_pair(path_a: str, path_b: str, n_games: int = 20, seed_base: int = 42) -> dict:
    """Chạy n_games trận giữa 2 model, trả thống kê."""
    name_a = os.path.splitext(os.path.basename(path_a))[0]
    name_b = os.path.splitext(os.path.basename(path_b))[0]
    bots   = [RLBot(path_a, label=name_a), RLBot(path_b, label=name_b)]
    wins   = [0, 0]; draws = 0

    for g in range(n_games):
        res = run_one_game(bots, board_w=11, board_h=11, seed=seed_base + g)
        if res.winner_idx == 0:   wins[0] += 1
        elif res.winner_idx == 1: wins[1] += 1
        else:                     draws   += 1

    return {"name_a": name_a, "name_b": name_b,
            "wins_a": wins[0], "wins_b": wins[1], "draws": draws, "n": n_games}


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    # ── 1. Round-robin gen9 nội bộ ───────────────────────────────────────────
    GAMES_PER_PAIR = 20
    pairs  = list(combinations(LETTERS, 2))   # 15 cặp
    n_total = len(pairs) * GAMES_PER_PAIR

    print(f"\n{'═'*58}")
    print(f"  GEN9 INTERNAL ROUND-ROBIN  ({len(pairs)} cặp × {GAMES_PER_PAIR} trận = {n_total})")
    print(f"{'═'*58}")

    # Bảng điểm: 3 điểm thắng, 1 điểm hoà
    points  = {l: 0   for l in LETTERS}
    wins_t  = {l: 0   for l in LETTERS}
    losses  = {l: 0   for l in LETTERS}
    draws_t = {l: 0   for l in LETTERS}
    matrix  = {l: {l2: (0,0,0) for l2 in LETTERS} for l in LETTERS}  # (W,D,L)
    all_pair_results = []

    t0 = time.time()
    for i, (la, lb) in enumerate(pairs):
        na = f"agent_{la}({NAMES_MAP[la]})"
        nb = f"agent_{lb}({NAMES_MAP[lb]})"
        res = run_pair(GEN9_PATHS[la], GEN9_PATHS[lb], GAMES_PER_PAIR)
        all_pair_results.append(res)

        wa, wb, dr = res["wins_a"], res["wins_b"], res["draws"]
        # điểm: thắng=3, hoà=1
        points[la]  += wa * 3 + dr
        points[lb]  += wb * 3 + dr
        wins_t[la]  += wa;  wins_t[lb]  += wb
        losses[la]  += wb;  losses[lb]  += wa
        draws_t[la] += dr;  draws_t[lb] += dr
        matrix[la][lb] = (wa, dr, wb)
        matrix[lb][la] = (wb, dr, wa)

        bar = "█" * int((i+1)/len(pairs)*20) + "░" * (20 - int((i+1)/len(pairs)*20))
        print(f"  [{bar}] {na} vs {nb}: {wa}-{dr}-{wb}")

    elapsed = time.time() - t0

    # ── Bảng xếp hạng ────────────────────────────────────────────────────────
    ranked = sorted(LETTERS, key=lambda l: (-points[l], -wins_t[l]))
    print(f"\n{'─'*58}")
    print(f"  BẢNG XẾP HẠNG GEN9  (sau {elapsed:.1f}s)")
    print(f"  {'#':>2}  {'Agent':<20}  {'Pts':>4}  {'W':>4}  {'D':>4}  {'L':>4}")
    print(f"{'─'*58}")
    for rank, l in enumerate(ranked, 1):
        crown = " ◀ CHAMPION" if rank == 1 else (" ◀ runner-up" if rank == 2 else "")
        print(f"  {rank:2d}  agent_{l} ({NAMES_MAP[l]:<6})  "
              f"{points[l]:>4}  {wins_t[l]:>4}  {draws_t[l]:>4}  {losses[l]:>4}{crown}")
    print(f"{'─'*58}")

    champion_letter  = ranked[0]
    champion_path    = GEN9_PATHS[champion_letter]
    champion_name    = f"agent_{champion_letter}({NAMES_MAP[champion_letter]})"

    # ── Ma trận thắng/thua ────────────────────────────────────────────────────
    print(f"\n  Ma trận (W-D-L mỗi hàng vs từng cột):")
    header = "        " + "  ".join(f"{l:^7}" for l in LETTERS)
    print("  " + header)
    for la in LETTERS:
        row = f"  {la}({NAMES_MAP[la][:3]})  "
        for lb in LETTERS:
            if la == lb:
                row += f"  {'─':^7}"
            else:
                w, d, lo = matrix[la][lb]
                row += f"  {w}-{d}-{lo:^3}"
        print(row)

    # ── 2. Thả CLAUDE vào arena với tất cả 6 gen9 ────────────────────────────
    print(f"\n{'═'*58}")
    print(f"  CLAUDE PHÂN THÂN vs GEN9 — Arena 7 rắn × 100 trận")
    print(f"{'═'*58}\n")

    # Build bot list: CLAUDE + 6 RL gen9
    bots_arena: List[BotBase] = [ClaudeBot()]
    for l in LETTERS:
        label = f"gen9_{l}({NAMES_MAP[l]})"
        bots_arena.append(RLBot(GEN9_PATHS[l], label=label))
    # 7 snakes total

    stats = run_tournament(bots_arena, n_games=100,
                           board_w=11, board_h=11, verbose=True)
    print_report(stats)

    # ── 3. Duel 1v1: CLAUDE vs champion gen9 ─────────────────────────────────
    print(f"\n{'═'*58}")
    print(f"  DUEL ĐẶC BIỆT: CLAUDE vs {champion_name} (20 trận 1v1)")
    print(f"{'═'*58}")

    claude_bot = ClaudeBot()
    champ_bot  = RLBot(champion_path, label=champion_name)
    duel_bots  = [claude_bot, champ_bot]
    cw, cc, dw = 0, 0, 0
    for g in range(20):
        res = run_one_game(duel_bots, 11, 11, seed=1000+g)
        if res.winner_idx == 0:   cw += 1
        elif res.winner_idx == 1: cc += 1
        else:                     dw += 1
    print(f"  CLAUDE: {cw}  |  {champion_name}: {cc}  |  Hoà: {dw}")
    print(f"  → {'CLAUDE thắng!' if cw > cc else champion_name+' thắng!' if cc > cw else 'Hòa đều!'}")

    # ── Lưu log ───────────────────────────────────────────────────────────────
    log_path = os.path.join(LOGS_DIR, f"gen9_roundrobin_{ts}.log")
    log_data = {
        "timestamp": ts,
        "roundrobin": all_pair_results,
        "ranking": [{"rank": i+1, "agent": l, "name": NAMES_MAP[l],
                     "points": points[l], "wins": wins_t[l],
                     "draws": draws_t[l], "losses": losses[l]}
                    for i, l in enumerate(ranked)],
        "champion": champion_letter,
        "arena_stats": stats,
        "claude_duel": {"claude_wins": cw, "champ_wins": cc, "draws": dw}
    }
    with open(log_path, "w") as f:
        json.dump(log_data, f, indent=2, ensure_ascii=False)
    print(f"\n  Log: {log_path}")


if __name__ == "__main__":
    main()
