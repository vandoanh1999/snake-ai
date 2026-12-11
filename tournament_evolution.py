#!/usr/bin/env python3
"""
tournament_evolution.py — Cross-generation evolution benchmark.

Chạy duel giữa các thế hệ model để chứng minh AI tiến hóa qua thời gian.
Kết quả lưu vào data/tournament_results.json + in ra ASCII report.

Usage:
  python tournament_evolution.py              # 200 games/duel
  python tournament_evolution.py --games 500  # more games, more accurate
  python tournament_evolution.py --quick      # 50 games/duel (fast test)
"""
from __future__ import annotations
import os, sys, json, time, math, argparse, random
from itertools import combinations
from typing import List, Tuple, Dict, Optional

sys.path.insert(0, os.path.dirname(__file__))
from battlesnake_arena import (
    RLBot, RandomBot, HungryBot, DefensiveBot, BotBase,
    run_one_game, BattlesnakeGame,
)

BASE = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE, "data")
os.makedirs(DATA_DIR, exist_ok=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def wilson_lo(wins: int, n: int, z: float = 1.96) -> float:
    if n == 0: return 0.0
    p = wins / n
    num = p + z*z/(2*n) - z * math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    den = 1 + z*z/n
    return max(0.0, num / den)


def duel_1v1(b1: BotBase, b2: BotBase, n: int, board: int = 11) -> Dict:
    w1 = w2 = draws = 0
    t0 = time.time()
    for i in range(n):
        r = run_one_game([b1, b2], board, board, seed=i)
        if r.winner_idx == 0:   w1 += 1
        elif r.winner_idx == 1: w2 += 1
        else:                   draws += 1
    elapsed = time.time() - t0
    wr1 = w1 / n
    return {
        "w1": w1, "w2": w2, "draws": draws, "n": n,
        "wr1": round(wr1, 4),
        "wr2": round(w2 / n, 4),
        "wilson_lo_1": round(wilson_lo(w1, n), 4),
        "elapsed_s": round(elapsed, 2),
    }


def load_gen_agents(gens: List[int]) -> Dict[str, BotBase]:
    """Load 1 champion agent per gen (agent_a.bin)."""
    agents: Dict[str, BotBase] = {}
    for g in gens:
        path = os.path.join(BASE, "models", f"gen{g}", "agent_a.bin")
        if os.path.exists(path):
            try:
                agents[f"gen{g}"] = RLBot(path, f"gen{g}")
            except Exception as e:
                print(f"  [SKIP] gen{g}: {e}")
    return agents


def load_standalone_models() -> Dict[str, BotBase]:
    models = {}
    candidates = {
        "dqn_best":  os.path.join(BASE, "model_dqn.bin.best"),
        "alpha":     os.path.join(BASE, "model_alpha.bin"),
    }
    for label, path in candidates.items():
        if os.path.exists(path):
            try:
                models[label] = RLBot(path, label)
            except Exception:
                pass
    return models


# ── Main benchmark ────────────────────────────────────────────────────────────

def run_evolution_benchmark(n_games: int = 200, board: int = 11) -> Dict:
    print(f"\n{'═'*60}")
    print(f"  SNAKE AI — EVOLUTION BENCHMARK  ({n_games} games/duel)")
    print(f"{'═'*60}")

    # 1. Load all agents
    gen_agents = load_gen_agents([6, 7, 8, 9])
    standalone  = load_standalone_models()
    reference   = {
        "defensive": DefensiveBot(),
        "hungry":    HungryBot(),
        "random":    RandomBot(),
    }

    all_bots: Dict[str, BotBase] = {}
    all_bots.update(reference)
    all_bots.update(standalone)
    all_bots.update(gen_agents)

    print(f"  Loaded {len(all_bots)} bots: {list(all_bots.keys())}")
    print()

    results = {}

    # 2. Each RL agent vs reference bots
    print("  [1/3] RL agents vs reference bots ...")
    rl_bots = {**standalone, **gen_agents}
    ref_results: Dict[str, Dict[str, Dict]] = {}

    for bot_name, bot in rl_bots.items():
        ref_results[bot_name] = {}
        for ref_name, ref_bot in reference.items():
            print(f"    {bot_name:12s} vs {ref_name:12s} ...", end=" ", flush=True)
            d = duel_1v1(bot, ref_bot, n_games, board)
            ref_results[bot_name][ref_name] = d
            print(f"WR={d['wr1']*100:.1f}%  ({d['w1']}W/{d['w2']}L/{d['draws']}D)")

    results["vs_reference"] = ref_results

    # 3. Cross-gen evolution matrix (gen6, gen7, gen8, gen9)
    print(f"\n  [2/3] Cross-gen evolution duels ...")
    gen_names = [n for n in gen_agents]
    evo_matrix: Dict[str, Dict[str, Dict]] = {}

    for n1, n2 in combinations(gen_names, 2):
        print(f"    {n1} vs {n2} ...", end=" ", flush=True)
        d = duel_1v1(gen_agents[n1], gen_agents[n2], n_games, board)
        evo_matrix.setdefault(n1, {})[n2] = d
        evo_matrix.setdefault(n2, {})[n1] = {
            "w1": d["w2"], "w2": d["w1"], "draws": d["draws"], "n": d["n"],
            "wr1": d["wr2"], "wr2": d["wr1"],
            "wilson_lo_1": round(wilson_lo(d["w2"], d["n"]), 4),
            "elapsed_s": d["elapsed_s"],
        }
        winner = n1 if d["wr1"] > d["wr2"] else n2
        print(f"{d['wr1']*100:.1f}% vs {d['wr2']*100:.1f}%  → {winner} wins")

    results["cross_gen"] = evo_matrix

    # 4. Best standalone models vs gen9
    print(f"\n  [3/3] Standalone models vs gen9 ...")
    standalone_vs_gen9: Dict[str, Dict] = {}
    if "gen9" in gen_agents:
        for name, bot in standalone.items():
            print(f"    {name:12s} vs gen9 ...", end=" ", flush=True)
            d = duel_1v1(bot, gen_agents["gen9"], n_games, board)
            standalone_vs_gen9[name] = d
            print(f"WR={d['wr1']*100:.1f}%")

    results["standalone_vs_gen9"] = standalone_vs_gen9

    return results


# ── ASCII Report ──────────────────────────────────────────────────────────────

def print_report(results: Dict):
    W = 70
    sep = "─" * W

    print(f"\n{'═'*W}")
    print(f"  EVOLUTION RESULTS SUMMARY")
    print(f"{'═'*W}")

    # Win-rate table vs reference
    print(f"\n  Win Rate vs Reference Bots (as % of games won):\n")
    hdr = f"  {'Agent':<14} {'vs random':>10} {'vs hungry':>10} {'vs defensive':>13}"
    print(hdr)
    print(f"  {sep[:60]}")

    vs_ref = results.get("vs_reference", {})
    # Sort by vs_random win rate
    sorted_agents = sorted(vs_ref.keys(),
                           key=lambda n: vs_ref[n].get("random", {}).get("wr1", 0))
    for name in sorted_agents:
        row = vs_ref[name]
        wr_rand = row.get("random", {}).get("wr1", 0) * 100
        wr_hung = row.get("hungry", {}).get("wr1", 0) * 100
        wr_def  = row.get("defensive", {}).get("wr1", 0) * 100
        tag = " *" if "gen9" in name or "dqn_best" in name else ""
        print(f"  {name:<14} {wr_rand:>9.1f}% {wr_hung:>9.1f}% {wr_def:>12.1f}%{tag}")

    print(f"\n  Reference bots: random=random moves, hungry=BFS-to-food,")
    print(f"  defensive=max-flood-fill (strongest heuristic).\n")

    # Cross-gen matrix
    cg = results.get("cross_gen", {})
    if cg:
        gens = sorted(cg.keys())
        print(f"\n  Cross-Generation Win Rate Matrix (row beats col %):\n")
        col_w = 9
        hdr2 = f"  {'':12}" + "".join(f"{g:>{col_w}}" for g in gens)
        print(hdr2)
        print(f"  {sep[:12 + len(gens)*col_w]}")
        for g1 in gens:
            row = f"  {g1:<12}"
            for g2 in gens:
                if g1 == g2:
                    row += f"{'—':>{col_w}}"
                else:
                    wr = cg.get(g1, {}).get(g2, {}).get("wr1", 0) * 100
                    row += f"{wr:>{col_w-1}.1f}%"
            print(row)

    # Quick narrative
    print(f"\n{'─'*W}")
    print(f"  KEY FINDING:")

    if "gen6" in cg and "gen9" in cg.get("gen6", {}):
        wr69 = cg["gen9"]["gen6"]["wr1"] * 100
        print(f"  gen9 beats gen6 by {wr69:.0f}% — {wr69/100*100:.0f}% win rate after multi-gen training.")

    if vs_ref:
        best_vs_def = max(vs_ref.items(), key=lambda x: x[1].get("defensive",{}).get("wr1",0))
        wr = best_vs_def[1]["defensive"]["wr1"] * 100
        print(f"  Best agent ({best_vs_def[0]}) reaches {wr:.1f}% win rate vs defensive bot.")

    print(f"{'═'*W}\n")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=200,
                    help="Number of games per duel (default 200)")
    ap.add_argument("--quick", action="store_true",
                    help="Quick run: 50 games/duel")
    ap.add_argument("--board", type=int, default=11,
                    help="Board size (default 11)")
    ap.add_argument("--out", default="data/tournament_results.json",
                    help="Output JSON path")
    args = ap.parse_args()

    if args.quick:
        args.games = 50

    t0 = time.time()
    results = run_evolution_benchmark(args.games, args.board)
    results["meta"] = {
        "n_games_per_duel": args.games,
        "board": f"{args.board}x{args.board}",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_elapsed_s": round(time.time() - t0, 1),
    }

    out_path = os.path.join(BASE, args.out)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Results saved → {out_path}")

    print_report(results)


if __name__ == "__main__":
    main()
