#!/usr/bin/env python3
"""
league_runner.py — Continual Self-Play League.

Tự động sinh thế hệ mới bằng cách train từ champion cũ, sau đó duel.
Nếu challenger thắng (Wilson 95% lower bound > threshold) → promote làm champion mới.

Usage:
  python league_runner.py                           # train từ gen9, tạo gen10+
  python league_runner.py --start_gen 9             # bắt đầu từ gen9
  python league_runner.py --max_gen 15              # train đến gen15
  python league_runner.py --duel_games 200          # 200 games/duel
  python league_runner.py --train_episodes 2000     # nhanh hơn default 5000
  python league_runner.py --dry_run                 # chỉ duel, không train

Architecture:
  champion = best agent from start_gen
  loop:
    challenger = finetune(champion, episodes=train_episodes)
    result = duel(challenger, champion, duel_games)
    if wilson_lo(challenger_wins) > 0.5:
      promote → champion = challenger, gen++
    else:
      discard challenger, try again (up to max_attempts)
"""
from __future__ import annotations
import os, sys, json, math, time, shutil, subprocess, argparse
from typing import Optional, Dict

BASE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE, "models")
DATA_DIR   = os.path.join(BASE, "data")
os.makedirs(DATA_DIR, exist_ok=True)

VD5_BIN = os.path.join(BASE, "vd5_dqn")


# ── Helpers ───────────────────────────────────────────────────────────────────

def wilson_lo(wins: int, n: int, z: float = 1.96) -> float:
    if n == 0: return 0.0
    p = wins / n
    num = p + z*z/(2*n) - z * math.sqrt(max(0, p*(1-p)/n + z*z/(4*n*n)))
    den = 1 + z*z/n
    return max(0.0, num / den)


def parse_duel_output(output: str) -> Dict:
    result = {"winrate": 0.0, "wilson_lo": 0.0, "promote": False, "raw": output}
    for line in output.splitlines():
        if line.startswith("CHALLENGER_WINRATE="):
            try: result["winrate"] = float(line.split("=")[1])
            except: pass
        elif line.startswith("CHALLENGER_WILSON_LO="):
            try: result["wilson_lo"] = float(line.split("=")[1])
            except: pass
        elif line.startswith("PROMOTE="):
            result["promote"] = line.strip() == "PROMOTE=1"
    return result


def run_vd5(args: list, timeout: int = 3600) -> str:
    cmd = [VD5_BIN] + args
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=BASE)
    return r.stdout + r.stderr


def run_duel(champion: str, challenger: str, episodes: int = 200,
             board: int = 20) -> Dict:
    """Duel challenger (new) vs champion (old). Returns parsed result."""
    # Note: vd5_dqn duel <doi_thu> <challenger> → challenger perspective
    out = run_vd5([
        "duel", champion, challenger,
        f"--episodes={episodes}",
        f"--board={board}",
        "--seed=42",
    ])
    return parse_duel_output(out)


def run_train(out_path: str, finetune_from: Optional[str] = None,
              episodes: int = 5000, board: int = 20,
              hidden: int = 32) -> str:
    """Train a new agent. Returns stdout+stderr."""
    args = [
        "train",
        f"--out={out_path}",
        f"--episodes={episodes}",
        f"--board={board}",
        f"--hidden={hidden}",
        "--eval_every=500",
    ]
    if finetune_from and os.path.exists(finetune_from):
        args.append(f"--finetune_from={finetune_from}")
    return run_vd5(args, timeout=7200)


def find_champion(gen: int) -> Optional[str]:
    """Find best available model for a generation."""
    gen_dir = os.path.join(MODELS_DIR, f"gen{gen}")
    # Prefer agent_a.bin (usually the most trained)
    for name in ["agent_a.bin", "agent_b.bin", "agent_c.bin"]:
        p = os.path.join(gen_dir, name)
        if os.path.exists(p):
            return p
    return None


def save_gen(model_path: str, gen: int, label: str = "agent_a"):
    gen_dir = os.path.join(MODELS_DIR, f"gen{gen}")
    os.makedirs(gen_dir, exist_ok=True)
    dest = os.path.join(gen_dir, f"{label}.bin")
    shutil.copy2(model_path, dest)
    print(f"  → Saved to {dest}")
    return dest


def log_result(entry: Dict, log_path: str):
    history = []
    if os.path.exists(log_path):
        with open(log_path) as f:
            try: history = json.load(f)
            except: pass
    history.append(entry)
    with open(log_path, "w") as f:
        json.dump(history, f, indent=2)


# ── Main league loop ──────────────────────────────────────────────────────────

def run_league(
    start_gen: int = 9,
    max_gen: int = 20,
    train_episodes: int = 5000,
    duel_games: int = 200,
    max_attempts: int = 3,
    promote_threshold: float = 0.50,
    board: int = 20,
    hidden: int = 32,
    dry_run: bool = False,
):
    log_path = os.path.join(DATA_DIR, "league_history.json")
    tmp_model = os.path.join(BASE, "league_tmp_challenger.bin")

    current_gen = start_gen
    champion_path = find_champion(current_gen)

    if champion_path is None:
        print(f"[ERROR] Không tìm thấy champion cho gen{current_gen}")
        sys.exit(1)

    print(f"\n{'═'*62}")
    print(f"  SNAKE AI CONTINUAL LEAGUE")
    print(f"  Champion: gen{current_gen} ({os.path.basename(champion_path)})")
    print(f"  Target:   gen{max_gen}")
    print(f"  Mode:     {'DRY RUN (duel only)' if dry_run else f'train {train_episodes} ep → duel {duel_games} games'}")
    print(f"{'═'*62}\n")

    while current_gen < max_gen:
        next_gen = current_gen + 1
        print(f"{'─'*62}")
        print(f"  [gen{current_gen} → gen{next_gen}]  champion: {champion_path}")
        print()

        promoted = False
        for attempt in range(1, max_attempts + 1):
            t0 = time.time()
            print(f"  Attempt {attempt}/{max_attempts}")

            if not dry_run:
                # Train challenger
                print(f"  Training challenger ({train_episodes} episodes) ...", flush=True)
                train_out = run_train(
                    out_path=tmp_model,
                    finetune_from=champion_path,
                    episodes=train_episodes,
                    board=board,
                    hidden=hidden,
                )
                # Print last few lines of training output
                lines = [l for l in train_out.splitlines() if l.strip()]
                for line in lines[-5:]:
                    print(f"    {line}")

                if not os.path.exists(tmp_model):
                    print(f"  [WARN] Training did not produce model, skipping attempt.")
                    continue
            else:
                # dry_run: use champion itself as "challenger" just to test duel
                tmp_model = champion_path

            # Duel
            print(f"  Dueling ({duel_games} games) ...", flush=True)
            duel_result = run_duel(champion_path, tmp_model, duel_games, board)
            elapsed = round(time.time() - t0, 1)

            wr  = duel_result["winrate"]
            wlo = duel_result["wilson_lo"]
            prm = duel_result["promote"]

            print(f"  Result: challenger WR={wr*100:.1f}%  Wilson95_lo={wlo*100:.1f}%"
                  f"  → {'PROMOTE ✓' if prm else 'no promote'}")

            entry = {
                "timestamp":    time.strftime("%Y-%m-%d %H:%M:%S"),
                "current_gen":  current_gen,
                "next_gen":     next_gen,
                "attempt":      attempt,
                "champion":     champion_path,
                "winrate":      wr,
                "wilson_lo":    wlo,
                "promoted":     prm,
                "elapsed_s":    elapsed,
                "dry_run":      dry_run,
            }
            log_result(entry, log_path)

            if prm or (not dry_run and wlo >= promote_threshold):
                new_champion = save_gen(tmp_model, next_gen, "agent_a")
                champion_path = new_champion
                current_gen = next_gen
                promoted = True
                print(f"\n  PROMOTED gen{next_gen}! WR={wr*100:.1f}%\n")
                break
            else:
                print(f"  Not promoted. Trying again ..." if attempt < max_attempts else "  Max attempts reached.")

        if not promoted:
            print(f"\n  [STUCK] Could not promote after {max_attempts} attempts.")
            print(f"  Consider: --train_episodes more, or manual inspection.")
            break

    print(f"\n{'═'*62}")
    print(f"  League finished. Final champion: gen{current_gen} ({champion_path})")
    print(f"  History saved → {log_path}")
    print(f"{'═'*62}\n")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Continual self-play league for Snake AI evolution."
    )
    ap.add_argument("--start_gen",        type=int,   default=9)
    ap.add_argument("--max_gen",          type=int,   default=12)
    ap.add_argument("--train_episodes",   type=int,   default=5000)
    ap.add_argument("--duel_games",       type=int,   default=200)
    ap.add_argument("--max_attempts",     type=int,   default=3)
    ap.add_argument("--promote_threshold",type=float, default=0.50)
    ap.add_argument("--board",            type=int,   default=20)
    ap.add_argument("--hidden",           type=int,   default=32)
    ap.add_argument("--dry_run",          action="store_true",
                    help="Duel only — no training")
    args = ap.parse_args()

    run_league(
        start_gen        = args.start_gen,
        max_gen          = args.max_gen,
        train_episodes   = args.train_episodes,
        duel_games       = args.duel_games,
        max_attempts     = args.max_attempts,
        promote_threshold= args.promote_threshold,
        board            = args.board,
        hidden           = args.hidden,
        dry_run          = args.dry_run,
    )


if __name__ == "__main__":
    main()
