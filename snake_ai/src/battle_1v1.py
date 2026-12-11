#!/usr/bin/env python3
"""
Trận sinh tử 1v1: model_5k.bin vs model_dueling_5k.bin
Chạy 20 trận, lưu log vào logs/, replay vào replay/
"""
from __future__ import annotations
import os, sys, time, random, json, datetime, argparse
from typing import List, Optional, Tuple, Dict

sys.path.insert(0, os.path.dirname(__file__))

# Import engine từ battlesnake_arena
from battlesnake_arena import (
    BattlesnakeGame, VD5Model, RLBot, Snake,
    BS_DX, BS_DY, DIRS, DR, DC, N_ACTIONS, encode_vd5,
    MAX_TURNS, START_HEALTH,
)

BASE = os.path.dirname(__file__)
LOGS_DIR   = os.path.join(BASE, "logs")
REPLAY_DIR = os.path.join(BASE, "replay")
os.makedirs(LOGS_DIR,   exist_ok=True)
os.makedirs(REPLAY_DIR, exist_ok=True)


# ── Extended game runner with self-collision + replay tracking ──────────────

def run_1v1_game(model_a_path: str, model_b_path: str,
                 board_sz: int = 11, seed: Optional[int] = None,
                 record_replay: bool = True) -> dict:
    """
    Chạy 1 trận, trả dict kết quả với:
      winner, winner_name, turns, food_a, food_b,
      self_col_a, self_col_b (bool), length_a, length_b (max trong game),
      death_reason_a, death_reason_b, replay_frames
    """
    rng = random.Random(seed)
    game = BattlesnakeGame(board_sz, board_sz, 2, seed=seed)

    model_a = VD5Model(model_a_path, label=os.path.splitext(os.path.basename(model_a_path))[0])
    model_b = VD5Model(model_b_path, label=os.path.splitext(os.path.basename(model_b_path))[0])
    bots = [
        RLBot(model_a_path, label=model_a.label),
        RLBot(model_b_path, label=model_b.label),
    ]

    name_a = model_a.label
    name_b = model_b.label

    death_reason = ["alive", "alive"]
    max_length   = [1, 1]
    frames: List[str] = []

    def snapshot_frame(turn: int, moves: Optional[List[str]] = None) -> str:
        H, W = game.H, game.W
        grid = [['.' ] * W for _ in range(H)]
        for f in game.food:
            r = (H-1) - f[1]; c = f[0]
            if 0 <= r < H and 0 <= c < W:
                grid[r][c] = '*'
        for si, s in enumerate(game.snakes):
            if not s.alive: continue
            ch = 'A' if si == 0 else 'B'
            for j, (x, y) in enumerate(s.body):
                r = (H-1) - y; c2 = x
                if 0 <= r < H and 0 <= c2 < W:
                    grid[r][c2] = ch.lower() if j > 0 else ch
        rows = [''.join(row) for row in grid]
        label_a = f"{name_a}(hp={game.snakes[0].health},len={len(game.snakes[0].body)})" \
                  if game.snakes[0].alive else f"{name_a}(DEAD)"
        label_b = f"{name_b}(hp={game.snakes[1].health},len={len(game.snakes[1].body)})" \
                  if game.snakes[1].alive else f"{name_b}(DEAD)"
        mv_str = f" | moves: A={moves[0]} B={moves[1]}" if moves else ""
        return f"Turn {turn:3d}{mv_str}\n" + '\n'.join(rows) + f"\n  A={label_a}  B={label_b}"

    # Custom step với death-reason tracking
    def step_with_tracking(moves_input: List[str]) -> bool:
        nonlocal death_reason
        H, W = game.H, game.W

        # Pre-step: lưu body trước khi di chuyển
        body_before = [list(s.body) for s in game.snakes]
        alive_before = [s.alive for s in game.snakes]

        # Tính new heads
        new_heads: Dict[int, Tuple[int,int]] = {}
        for i, s in enumerate(game.snakes):
            if not s.alive: continue
            mv = moves_input[i] if moves_input[i] in BS_DX else "up"
            new_heads[i] = (s.head[0] + BS_DX[mv], s.head[1] + BS_DY[mv])

        # Body set (không tính đuôi vacate)
        body_set: set = set()
        for s in game.snakes:
            if not s.alive: continue
            for j, seg in enumerate(s.body):
                if j == len(s.body)-1 and not s.just_ate: continue
                body_set.add(seg)

        # Pre-detect death reasons trước khi game.step chạy
        for i, s in enumerate(game.snakes):
            if not s.alive: continue
            if death_reason[i] != "alive": continue
            nx, ny = new_heads[i]

            # Tường
            if nx < 0 or nx >= W or ny < 0 or ny >= H:
                death_reason[i] = "wall"
                continue
            # Đói
            if s.health - 1 <= 0:
                death_reason[i] = "starvation"
                continue
            # Collision
            if (nx, ny) in body_set:
                # Self-collision vs enemy-body
                own_body = set(body_before[i][:-1])  # không tính đuôi (sẽ vacate)
                if (nx, ny) in own_body:
                    death_reason[i] = "self_collision"
                else:
                    death_reason[i] = "body_collision"

        # Head-to-head (approximate pre-detect)
        pos_map: Dict[Tuple,int] = {}
        for i, s in enumerate(game.snakes):
            if not s.alive: continue
            # skip if already detected death
            nx, ny = new_heads.get(i, s.head)
            if (nx, ny) in pos_map:
                j = pos_map[(nx,ny)]
                if s.length <= game.snakes[j].length and death_reason[i] == "alive":
                    death_reason[i] = "head_collision"
                if game.snakes[j].length <= s.length and death_reason[j] == "alive":
                    death_reason[j] = "head_collision"
            else:
                pos_map[(nx,ny)] = i

        result = game.step(moves_input)

        # Cập nhật max length
        for i, s in enumerate(game.snakes):
            cur_len = len(s.body)
            if cur_len > max_length[i]:
                max_length[i] = cur_len

        return result

    # Frame đầu
    if record_replay:
        frames.append(snapshot_frame(0))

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

        step_with_tracking(moves)

        if record_replay:
            frames.append(snapshot_frame(game.turn, moves))

    # Xác định winner
    alive_a = game.snakes[0].alive
    alive_b = game.snakes[1].alive
    if alive_a and not alive_b:
        winner = 0; winner_name = name_a
    elif alive_b and not alive_a:
        winner = 1; winner_name = name_b
    else:
        winner = None; winner_name = "DRAW"

    return {
        "winner":        winner,
        "winner_name":   winner_name,
        "turns":         game.turn,
        "food_a":        game.snakes[0].food_eaten,
        "food_b":        game.snakes[1].food_eaten,
        "max_len_a":     max_length[0],
        "max_len_b":     max_length[1],
        "death_reason_a": death_reason[0],
        "death_reason_b": death_reason[1],
        "self_col_a":    death_reason[0] == "self_collision",
        "self_col_b":    death_reason[1] == "self_collision",
        "timeout":       game.turn >= MAX_TURNS,
        "name_a":        name_a,
        "name_b":        name_b,
        "frames":        frames,
    }


def render_replay(result: dict) -> str:
    sep = "─" * 15
    lines = [
        f"{'═'*40}",
        f"  REPLAY — {result['name_a']} vs {result['name_b']}",
        f"  Winner : {result['winner_name']}  ({result['turns']} turns)",
        f"  Death A: {result['death_reason_a']}",
        f"  Death B: {result['death_reason_b']}",
        f"{'═'*40}",
        "",
    ]
    for frame in result["frames"]:
        lines.append(frame)
        lines.append(sep)
    return "\n".join(lines)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Battle 1v1: model_5k vs model_dueling_5k")
    parser.add_argument("--model_a", default="model_5k.bin")
    parser.add_argument("--model_b", default="model_dueling_5k.bin")
    parser.add_argument("--games",   type=int, default=20)
    parser.add_argument("--board",   type=int, default=11)
    parser.add_argument("--seed",    type=int, default=42)
    args = parser.parse_args()

    if not os.path.exists(args.model_a):
        print(f"[ERR] Không tìm thấy: {args.model_a}"); sys.exit(1)
    if not os.path.exists(args.model_b):
        print(f"[ERR] Không tìm thấy: {args.model_b}"); sys.exit(1)

    name_a = os.path.splitext(os.path.basename(args.model_a))[0]
    name_b = os.path.splitext(os.path.basename(args.model_b))[0]
    ts     = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    print(f"\n{'═'*50}")
    print(f"  TRẬN SINH TỬ 1v1")
    print(f"  P1 (A): {name_a}")
    print(f"  P2 (B): {name_b}")
    print(f"  Số trận: {args.games}  |  Board: {args.board}×{args.board}")
    print(f"{'═'*50}\n")

    results = []
    wins_a = wins_b = draws = 0
    self_col_a = self_col_b = 0
    total_len_a = total_len_b = 0
    total_food_a = total_food_b = 0
    total_turns = 0

    best_game_idx = None
    best_score    = -1

    t0 = time.time()
    for g in range(args.games):
        seed = args.seed + g
        res  = run_1v1_game(args.model_a, args.model_b, args.board, seed=seed)
        results.append(res)

        # Stats
        if res["winner"] == 0:    wins_a += 1
        elif res["winner"] == 1:  wins_b += 1
        else:                     draws  += 1

        if res["self_col_a"]: self_col_a += 1
        if res["self_col_b"]: self_col_b += 1
        total_len_a   += res["max_len_a"]
        total_len_b   += res["max_len_b"]
        total_food_a  += res["food_a"]
        total_food_b  += res["food_b"]
        total_turns   += res["turns"]

        # "best game" = nhiều lượt nhất (kịch tính nhất)
        score = res["turns"] + (res["food_a"] + res["food_b"]) * 3
        if score > best_score:
            best_score = score; best_game_idx = g

        status = f"  Game {g+1:2d}/{args.games}: {res['turns']:3d} turns | " \
                 f"winner={res['winner_name']:<20} | " \
                 f"deathA={res['death_reason_a']:<18} deathB={res['death_reason_b']}"
        print(status)

        # Lưu replay
        replay_path = os.path.join(REPLAY_DIR, f"battle_1v1_g{g+1:02d}_{ts}.txt")
        with open(replay_path, "w") as f:
            f.write(render_replay(res))

    elapsed = time.time() - t0

    # ── Summary ──────────────────────────────────────────────────────────────
    n = args.games
    avg_len_a   = total_len_a   / n
    avg_len_b   = total_len_b   / n
    avg_food_a  = total_food_a  / n
    avg_food_b  = total_food_b  / n
    avg_turns   = total_turns   / n
    wr_a = wins_a / n * 100
    wr_b = wins_b / n * 100

    print(f"\n{'═'*60}")
    print(f"  KẾT QUẢ CUỐI  ({n} trận, {elapsed:.1f}s)")
    print(f"{'─'*60}")
    print(f"  {'':20s}  {'P1 '+name_a:>22}  {'P2 '+name_b:>22}")
    print(f"  {'Thắng':20s}  {wins_a:>22}  {wins_b:>22}")
    print(f"  {'Winrate':20s}  {wr_a:>21.1f}%  {wr_b:>21.1f}%")
    print(f"  {'Độ dài TB (max)':20s}  {avg_len_a:>22.2f}  {avg_len_b:>22.2f}")
    print(f"  {'Mồi ăn TB':20s}  {avg_food_a:>22.2f}  {avg_food_b:>22.2f}")
    print(f"  {'Tự đâm (self_col)':20s}  {self_col_a:>22}  {self_col_b:>22}")
    print(f"  {'Lượt TB':20s}  {avg_turns:>22.1f}")
    print(f"  {'Hoà':20s}  {draws:>22}")
    print(f"{'═'*60}")
    print(f"  Trận hay nhất (#best): Game #{best_game_idx+1}  ({best_score} pts)")
    print(f"{'═'*60}\n")

    # ── Lưu log JSON ─────────────────────────────────────────────────────────
    log_path = os.path.join(LOGS_DIR, f"battle_1v1_{ts}.log")
    best_replay_path = os.path.join(REPLAY_DIR, f"battle_1v1_best_{ts}.txt")

    log_data = {
        "timestamp": ts,
        "model_a": args.model_a,
        "model_b": args.model_b,
        "games": n,
        "board": args.board,
        "wins_a": wins_a, "wins_b": wins_b, "draws": draws,
        "winrate_a": wr_a, "winrate_b": wr_b,
        "avg_len_a": avg_len_a, "avg_len_b": avg_len_b,
        "avg_food_a": avg_food_a, "avg_food_b": avg_food_b,
        "avg_turns": avg_turns,
        "self_col_a": self_col_a, "self_col_b": self_col_b,
        "best_game_idx": best_game_idx,
        "results": [
            {k: v for k, v in r.items() if k != "frames"}
            for r in results
        ]
    }
    with open(log_path, "w") as f:
        json.dump(log_data, f, indent=2, ensure_ascii=False)
    print(f"  Log đã lưu: {log_path}")

    # Lưu replay trận hay nhất riêng
    best_replay_text = render_replay(results[best_game_idx])
    with open(best_replay_path, "w") as f:
        f.write(best_replay_text)
    print(f"  Replay hay nhất: {best_replay_path}")

    # In phần đầu replay trận hay nhất để bình luận
    print(f"\n{'─'*50}")
    print(f"  PREVIEW TRẬN HAY NHẤT (Game #{best_game_idx+1}):")
    print(f"{'─'*50}")
    preview_lines = best_replay_text.split('\n')
    # In 50 dòng đầu (header + vài frame)
    for line in preview_lines[:60]:
        print(line)
    print(f"  ... (xem full: {best_replay_path})")

    return log_path, best_replay_path, results[best_game_idx]


if __name__ == "__main__":
    main()
