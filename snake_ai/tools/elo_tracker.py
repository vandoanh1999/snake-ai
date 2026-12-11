#!/usr/bin/env python3
"""
elo_tracker.py — Standalone Elo tracker for snake_evo models.

Usage:
  elo_tracker.py add model.evo [--name=alias]
  elo_tracker.py duel a.evo b.evo [--episodes=200]
  elo_tracker.py list
  elo_tracker.py tournament --dir=models/evo

Elo update: standard 32K formula.
Wilson 95% CI on win rate.
DB saved to logs/elo_db.json.
"""

import argparse
import json
import math
import os
import subprocess
import sys
from datetime import datetime, timezone


ELO_DB_PATH = "logs/elo_db.json"
K_FACTOR = 32.0


# ── Elo arithmetic ────────────────────────────────────────────────────────────

def expected_score(ra: float, rb: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))


def update_elo(ra: float, rb: float, score_a: float):
    """score_a: 1=win, 0.5=draw, 0=loss for A."""
    ea = expected_score(ra, rb)
    new_ra = ra + K_FACTOR * (score_a - ea)
    new_rb = rb + K_FACTOR * ((1.0 - score_a) - (1.0 - ea))
    return new_ra, new_rb


def wilson_ci(wins: int, n: int, z: float = 1.96):
    """Wilson 95% confidence interval for a binomial proportion."""
    if n == 0:
        return 0.0, 0.0, 1.0
    p = wins / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, centre - spread), min(1.0, centre + spread)


# ── DB helpers ────────────────────────────────────────────────────────────────

def load_db(path: str = ELO_DB_PATH) -> dict:
    if os.path.isfile(path):
        with open(path) as f:
            return json.load(f)
    return {"models": {}, "duels": []}


def save_db(db: dict, path: str = ELO_DB_PATH):
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(db, f, indent=2)


def model_key(path: str) -> str:
    """Canonical key: absolute path."""
    return os.path.abspath(path)


def ensure_model(db: dict, path: str, name: str = None) -> str:
    key = model_key(path)
    if key not in db["models"]:
        db["models"][key] = {
            "path": key,
            "name": name or os.path.basename(path),
            "elo": 1500.0,
            "wins": 0,
            "losses": 0,
            "draws": 0,
            "added": datetime.now(timezone.utc).isoformat(),
        }
    elif name:
        db["models"][key]["name"] = name
    return key


# ── Run duel via snake_evo evo_duel ──────────────────────────────────────────

def run_duel(path_a: str, path_b: str, episodes: int) -> dict:
    """
    Run snake_evo evo_duel and parse results.
    snake_evo evo_duel prints lines like:
      Duel: A_wins=NNN B_wins=NNN draws=NNN
    Returns {"a_wins": int, "b_wins": int, "draws": int, "episodes": int}
    """
    # binary at repo root (one level above tools/)
    snake_evo = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "snake_evo")
    snake_evo = os.path.normpath(snake_evo)
    if not os.path.isfile(snake_evo):
        snake_evo = "snake_evo"

    cmd = [snake_evo, "evo_duel", path_a, path_b, f"--episodes={episodes}"]
    print(f"Running: {' '.join(cmd)}")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    except FileNotFoundError:
        print("ERROR: snake_evo binary not found. Build it first.", file=sys.stderr)
        sys.exit(1)

    output = result.stdout + result.stderr
    print(output.strip())

    # Parse duel results — look for summary line(s)
    a_wins = b_wins = draws = 0
    for line in output.splitlines():
        line_l = line.lower()
        if "a_wins" in line_l or "a wins" in line_l:
            # Try formats: "A_wins=NNN" or "A wins: NNN"
            import re
            m = re.search(r"a[_ ]wins[=:\s]+(\d+)", line_l)
            if m:
                a_wins = int(m.group(1))
            m = re.search(r"b[_ ]wins[=:\s]+(\d+)", line_l)
            if m:
                b_wins = int(m.group(1))
            m = re.search(r"draws?[=:\s]+(\d+)", line_l)
            if m:
                draws = int(m.group(1))

    # Fallback: if output has just win/loss counts on separate lines
    if a_wins == 0 and b_wins == 0 and draws == 0:
        import re
        nums = re.findall(r'\b(\d+)\b', output)
        if len(nums) >= 3:
            try:
                a_wins, b_wins, draws = int(nums[0]), int(nums[1]), int(nums[2])
            except Exception:
                pass

    total = a_wins + b_wins + draws
    if total == 0:
        # snake_evo evo_duel may not output parseable results; treat as tie
        print("WARNING: could not parse duel output, treating as draw.", file=sys.stderr)
        draws = episodes
        total = episodes

    return {"a_wins": a_wins, "b_wins": b_wins, "draws": draws, "episodes": total}


# ── Commands ─────────────────────────────────────────────────────────────────

def cmd_add(args):
    db = load_db()
    path = os.path.abspath(args.model)
    if not os.path.isfile(path):
        print(f"ERROR: file not found: {path}", file=sys.stderr)
        sys.exit(1)
    key = ensure_model(db, path, args.name)
    save_db(db)
    m = db["models"][key]
    print(f"Added: {m['name']} ({key}) — Elo={m['elo']:.0f}")


def cmd_duel(args):
    db = load_db()
    path_a = os.path.abspath(args.model_a)
    path_b = os.path.abspath(args.model_b)
    for p in [path_a, path_b]:
        if not os.path.isfile(p):
            print(f"ERROR: file not found: {p}", file=sys.stderr)
            sys.exit(1)

    ka = ensure_model(db, path_a)
    kb = ensure_model(db, path_b)

    result = run_duel(path_a, path_b, args.episodes)
    a_wins, b_wins, draws, total = (
        result["a_wins"], result["b_wins"], result["draws"], result["episodes"]
    )

    ma = db["models"][ka]
    mb = db["models"][kb]
    ra, rb = ma["elo"], mb["elo"]

    # Apply one Elo update per game
    for _ in range(a_wins):
        ra, rb = update_elo(ra, rb, 1.0)
    for _ in range(b_wins):
        ra, rb = update_elo(ra, rb, 0.0)
    for _ in range(draws):
        ra, rb = update_elo(ra, rb, 0.5)

    ma["elo"] = round(ra, 2)
    mb["elo"] = round(rb, 2)
    ma["wins"]   += a_wins;  ma["losses"] += b_wins;  ma["draws"] += draws
    mb["wins"]   += b_wins;  mb["losses"] += a_wins;  mb["draws"] += draws

    # Wilson CI for A
    wr, lo, hi = wilson_ci(a_wins, total)

    # Log duel
    db["duels"].append({
        "ts": datetime.now(timezone.utc).isoformat(),
        "a": ka, "b": kb,
        "a_wins": a_wins, "b_wins": b_wins, "draws": draws, "episodes": total,
        "a_elo_after": ma["elo"], "b_elo_after": mb["elo"],
    })

    save_db(db)

    print(f"\nDuel result: {ma['name']} vs {mb['name']}")
    print(f"  A wins={a_wins}  B wins={b_wins}  draws={draws}  total={total}")
    print(f"  A win rate: {wr:.3f}  Wilson 95% CI: [{lo:.3f}, {hi:.3f}]")
    print(f"  New Elo — {ma['name']}: {ma['elo']:.0f}  {mb['name']}: {mb['elo']:.0f}")


def cmd_list(args):
    db = load_db()
    if not db["models"]:
        print("No models registered. Use: elo_tracker.py add model.evo")
        return

    models = sorted(db["models"].values(), key=lambda m: m["elo"], reverse=True)
    header = f"{'Rank':<5} {'Name':<30} {'Elo':>7} {'W':>6} {'L':>6} {'D':>6} {'WR':>7} {'95% CI':>18}"
    print(header)
    print("-" * len(header))
    for rank, m in enumerate(models, 1):
        total = m["wins"] + m["losses"] + m["draws"]
        wr, lo, hi = wilson_ci(m["wins"], total)
        ci_str = f"[{lo:.3f},{hi:.3f}]" if total > 0 else "   n/a   "
        print(
            f"{rank:<5} {m['name']:<30} {m['elo']:>7.0f} "
            f"{m['wins']:>6} {m['losses']:>6} {m['draws']:>6} "
            f"{wr:>7.3f} {ci_str:>18}"
        )


def cmd_tournament(args):
    directory = args.dir
    if not os.path.isdir(directory):
        print(f"ERROR: directory not found: {directory}", file=sys.stderr)
        sys.exit(1)

    files = sorted(
        os.path.join(directory, f)
        for f in os.listdir(directory)
        if f.endswith(".evo")
    )
    if len(files) < 2:
        print(f"ERROR: need at least 2 .evo files in {directory}", file=sys.stderr)
        sys.exit(1)

    print(f"Tournament: {len(files)} models, {len(files)*(len(files)-1)//2} matchups")

    db = load_db()
    for p in files:
        ensure_model(db, p)
    save_db(db)

    # Round-robin
    total_matchups = len(files) * (len(files) - 1) // 2
    done = 0
    for i in range(len(files)):
        for j in range(i + 1, len(files)):
            done += 1
            pa, pb = files[i], files[j]
            na = db["models"][model_key(pa)]["name"]
            nb = db["models"][model_key(pb)]["name"]
            print(f"\n[{done}/{total_matchups}] {na} vs {nb}")

            # Re-load DB to get latest Elo before each duel
            db = load_db()
            ka = ensure_model(db, pa)
            kb = ensure_model(db, pb)

            result = run_duel(pa, pb, args.episodes)
            a_wins, b_wins, draws, total = (
                result["a_wins"], result["b_wins"], result["draws"], result["episodes"]
            )

            ma = db["models"][ka]
            mb = db["models"][kb]
            ra, rb = ma["elo"], mb["elo"]

            for _ in range(a_wins):
                ra, rb = update_elo(ra, rb, 1.0)
            for _ in range(b_wins):
                ra, rb = update_elo(ra, rb, 0.0)
            for _ in range(draws):
                ra, rb = update_elo(ra, rb, 0.5)

            ma["elo"] = round(ra, 2)
            mb["elo"] = round(rb, 2)
            ma["wins"]   += a_wins;  ma["losses"] += b_wins;  ma["draws"] += draws
            mb["wins"]   += b_wins;  mb["losses"] += a_wins;  mb["draws"] += draws

            db["duels"].append({
                "ts": datetime.now(timezone.utc).isoformat(),
                "a": ka, "b": kb,
                "a_wins": a_wins, "b_wins": b_wins, "draws": draws, "episodes": total,
                "a_elo_after": ma["elo"], "b_elo_after": mb["elo"],
            })
            save_db(db)
            print(f"  → {na}: {ma['elo']:.0f}  {nb}: {mb['elo']:.0f}")

    print("\nFinal leaderboard:")
    cmd_list(argparse.Namespace())


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Elo tracker for snake_evo models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # add
    p_add = sub.add_parser("add", help="Register a model")
    p_add.add_argument("model", help="Path to .evo file")
    p_add.add_argument("--name", default=None, help="Human-readable alias")

    # duel
    p_duel = sub.add_parser("duel", help="1v1 duel between two models")
    p_duel.add_argument("model_a", help="Path to first .evo file")
    p_duel.add_argument("model_b", help="Path to second .evo file")
    p_duel.add_argument("--episodes", type=int, default=200, help="Number of episodes")

    # list
    sub.add_parser("list", help="Print Elo leaderboard")

    # tournament
    p_tour = sub.add_parser("tournament", help="Round-robin tournament")
    p_tour.add_argument("--dir", required=True, help="Directory with .evo files")
    p_tour.add_argument("--episodes", type=int, default=200, help="Episodes per matchup")

    args = parser.parse_args()

    if args.cmd == "add":
        cmd_add(args)
    elif args.cmd == "duel":
        cmd_duel(args)
    elif args.cmd == "list":
        cmd_list(args)
    elif args.cmd == "tournament":
        cmd_tournament(args)


if __name__ == "__main__":
    main()
