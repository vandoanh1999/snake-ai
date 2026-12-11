#!/usr/bin/env python3
"""
evo_runner.py — Orchestration layer for snake_evo population training.

Wraps snake_evo binary, tracks Elo with confidence intervals,
logs MAP-Elites progress, and auto-promotes champions.

Usage:
  python evo_runner.py                            # train 16 agents, 50k episodes
  python evo_runner.py --pop=8 --episodes=20000  # smaller run
  python evo_runner.py --resume                   # resume from last checkpoint
  python evo_runner.py --eval best.evo            # eval one agent
  python evo_runner.py --duel a.evo b.evo         # head-to-head
"""

from __future__ import annotations
import os, sys, json, math, time, shutil, subprocess, argparse, re
from pathlib import Path
from typing import Optional

BASE = Path(__file__).parent
EVO_BIN = BASE / "snake_evo"
MODELS_DIR = BASE / "models" / "evo"
LOG_DIR = BASE / "logs"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


# ── Elo rating with confidence intervals ─────────────────────────────────────

def elo_update(ra: float, rb: float, score_a: float, k: float = 32.0) -> tuple[float, float]:
    """score_a = 1 (A wins), 0.5 (tie), 0 (B wins)"""
    ea = 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))
    delta = k * (score_a - ea)
    return ra + delta, rb - delta


def wilson_lo(wins: int, n: int, z: float = 1.96) -> float:
    if n == 0: return 0.0
    p = wins / n
    num = p + z*z/(2*n) - z * math.sqrt(max(0, p*(1-p)/n + z*z/(4*n*n)))
    den = 1 + z*z/n
    return max(0.0, num / den)


def elo_ci(elo: float, n_games: int) -> tuple[float, float]:
    """95% CI assuming ~400 std for 0 games, narrowing with sqrt(n)"""
    std = 400.0 / max(1.0, math.sqrt(n_games))
    return elo - 1.96 * std, elo + 1.96 * std


# ── Log parser ───────────────────────────────────────────────────────────────

def parse_train_log(line: str) -> Optional[dict]:
    """Parse progress lines from snake_evo evo_train stderr."""
    # [ep=   100 0.3s] a0=0.01 a1=0.02 ...
    m = re.match(r'\[ep=\s*(\d+)\s+([\d.]+)s\](.+)', line)
    if m:
        ep = int(m.group(1))
        elapsed = float(m.group(2))
        agents_str = m.group(3)
        agents = {}
        for am in re.finditer(r'a(\d+)=([\d.]+)', agents_str):
            agents[int(am.group(1))] = float(am.group(2))
        arch_m = re.search(r'arch=(\d+)', agents_str)
        arch = int(arch_m.group(1)) if arch_m else 0
        return {'type': 'progress', 'ep': ep, 'elapsed': elapsed, 'agents': agents, 'archive': arch}

    # [EVAL ep=500] best_agent=2 eval_r=45.49 ★ BEST
    m = re.match(r'\[EVAL ep=(\d+)\] best_agent=(\d+) eval_r=([\d.]+)', line)
    if m:
        return {'type': 'eval', 'ep': int(m.group(1)), 'best_agent': int(m.group(2)),
                'eval_r': float(m.group(3)), 'is_best': '★' in line}

    # [PBT ep=500] archive=7/100
    m = re.match(r'\[PBT ep=(\d+)\] archive=(\d+)/(\d+)', line)
    if m:
        return {'type': 'pbt', 'ep': int(m.group(1)), 'archive': int(m.group(2)),
                'archive_total': int(m.group(3))}

    return None


# ── Training run ─────────────────────────────────────────────────────────────

def run_training(args: argparse.Namespace) -> None:
    out_dir = str(MODELS_DIR)

    cmd = [str(EVO_BIN), "evo_train",
           f"--pop={args.pop}",
           f"--episodes={args.episodes}",
           f"--hidden={args.hidden}",
           f"--board={args.board}",
           f"--max_steps={args.max_steps}",
           f"--traj_len={args.traj_len}",
           f"--pbt_every={args.pbt_every}",
           f"--eval_every={args.eval_every}",
           f"--log_every={args.log_every}",
           f"--seed={args.seed}",
           f"--out_dir={out_dir}"]

    print(f"[evo_runner] Starting training: {' '.join(cmd[1:3])} ...")
    print(f"[evo_runner] Output: {out_dir}")
    print(f"[evo_runner] Log: {LOG_DIR / 'train.jsonl'}")

    log_path = LOG_DIR / "train.jsonl"
    history = []
    best_eval = -1e9

    with open(log_path, 'a') as logf:
        proc = subprocess.Popen(cmd, stderr=subprocess.PIPE, text=True, cwd=str(BASE))
        try:
            for line in proc.stderr:
                line = line.rstrip()
                sys.stderr.write(line + '\n')
                sys.stderr.flush()

                parsed = parse_train_log(line)
                if parsed:
                    parsed['ts'] = time.time()
                    logf.write(json.dumps(parsed) + '\n')
                    logf.flush()
                    history.append(parsed)

                    if parsed['type'] == 'eval' and parsed['is_best']:
                        best_eval = parsed['eval_r']
                        print(f"[evo_runner] ★ New best: eval_r={best_eval:.2f} (ep={parsed['ep']})")

        except KeyboardInterrupt:
            print("\n[evo_runner] Interrupted. Sending SIGTERM...")
            proc.terminate()

        proc.wait()

    print(f"\n[evo_runner] Training complete. Best eval_r={best_eval:.2f}")
    print(f"[evo_runner] Models saved to {out_dir}")

    # Print final summary
    summary_path = LOG_DIR / "summary.json"
    summary = {
        'episodes': args.episodes,
        'pop': args.pop,
        'best_eval_r': best_eval,
        'n_eval_entries': sum(1 for h in history if h['type']=='eval'),
        'n_pbt_steps': sum(1 for h in history if h['type']=='pbt'),
        'final_archive': next((h['archive'] for h in reversed(history) if 'archive' in h), 0),
    }
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"[evo_runner] Summary: {summary}")


# ── Eval single agent ─────────────────────────────────────────────────────────

def run_eval(model_path: str, episodes: int = 200, board: int = 20) -> dict:
    cmd = [str(EVO_BIN), "evo_eval", model_path,
           f"--episodes={episodes}", f"--board={board}"]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(BASE))
    output = r.stdout + r.stderr

    result = {}
    for line in output.splitlines():
        m = re.search(r'A2C agent:\s+([\d.-]+)', line)
        if m: result['a2c_r'] = float(m.group(1))
        m = re.search(r'Greedy flood:\s+([\d.-]+)', line)
        if m: result['greedy_r'] = float(m.group(1))
        m = re.search(r'Random:\s+([\d.-]+)', line)
        if m: result['random_r'] = float(m.group(1))

    if 'a2c_r' in result:
        print(f"\n[EVAL] {Path(model_path).name}")
        print(f"  A2C:    {result['a2c_r']:>8.2f}")
        print(f"  Greedy: {result['greedy_r']:>8.2f}")
        print(f"  Random: {result['random_r']:>8.2f}")
        if 'greedy_r' in result and result['greedy_r'] != 0:
            ratio = result['a2c_r'] / abs(result['greedy_r'])
            print(f"  A2C/Greedy ratio: {ratio:.3f}")
    else:
        print(output)
    return result


# ── Duel two agents ───────────────────────────────────────────────────────────

def run_duel(path_a: str, path_b: str, episodes: int = 200) -> dict:
    cmd = [str(EVO_BIN), "evo_duel", path_a, path_b, f"--episodes={episodes}"]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(BASE))

    result = {'winrate': 0.5, 'wilson_lo': 0.5, 'promote': False}
    for line in r.stdout.splitlines():
        if line.startswith("CHALLENGER_WINRATE="):
            result['winrate'] = float(line.split("=")[1])
        elif line.startswith("CHALLENGER_WILSON_LO="):
            result['wilson_lo'] = float(line.split("=")[1])
        elif line.startswith("PROMOTE="):
            result['promote'] = line.strip() == "PROMOTE=1"
    print(r.stderr.strip())
    print(f"[DUEL] B winrate={result['winrate']:.3f} wilson_lo={result['wilson_lo']:.3f} promote={result['promote']}")
    return result


# ── League tournament ─────────────────────────────────────────────────────────

def run_league(out_dir: str, episodes_per_match: int = 100) -> None:
    """Round-robin tournament among all .evo files in out_dir."""
    models = sorted(Path(out_dir).glob("*.evo"))
    if len(models) < 2:
        print("Need at least 2 .evo models for league")
        return

    print(f"[LEAGUE] {len(models)} agents, {len(models)*(len(models)-1)//2} matches")
    elo = {str(m): 1500.0 for m in models}
    games = {str(m): 0 for m in models}
    wins = {str(m): 0 for m in models}

    for i, m_a in enumerate(models):
        for j, m_b in enumerate(models):
            if j <= i: continue
            result = run_duel(str(m_a), str(m_b), episodes=episodes_per_match)
            # result['winrate'] is B's winrate
            score_a = 1.0 - result['winrate']
            elo[str(m_a)], elo[str(m_b)] = elo_update(elo[str(m_a)], elo[str(m_b)], score_a)
            games[str(m_a)] += episodes_per_match
            games[str(m_b)] += episodes_per_match
            if score_a > 0.5: wins[str(m_a)] += 1
            else: wins[str(m_b)] += 1
            print(f"  {m_a.stem} vs {m_b.stem}: A_winrate={score_a:.3f}")

    # Print ranking
    print("\n╔══════════════════════════════════════════╗")
    print("║  LEAGUE RESULTS (Elo ranking)")
    print("╠══════════════════════════════════════════╣")
    ranked = sorted(elo.items(), key=lambda x: -x[1])
    for rank, (model, elo_r) in enumerate(ranked, 1):
        name = Path(model).stem
        n = games[model]
        lo, hi = elo_ci(elo_r, n)
        w = wins[model]
        total_m = max(1, len(models)-1)
        print(f"║  {rank:2d}. {name:30s} Elo={elo_r:6.0f} [{lo:.0f},{hi:.0f}] wins={w}/{total_m}")
    print("╚══════════════════════════════════════════╝")

    # Save results
    results = [{'model': Path(m).stem, 'elo': e, 'games': games[m], 'wins': wins[m]}
               for m, e in ranked]
    out_path = LOG_DIR / "league_results.json"
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")


# ── MAP-Elites archive viewer ─────────────────────────────────────────────────

def view_archive(arch_path: Optional[str] = None) -> None:
    if arch_path is None:
        arch_path = str(MODELS_DIR / "archive.map")
    cmd = [str(EVO_BIN), "evo_archive", f"--archive={arch_path}"]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(BASE))
    print(r.stdout)
    if r.stderr: print(r.stderr[:200])


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description="Snake Evo Runner")
    sub = p.add_subparsers(dest='cmd')

    # train
    t = sub.add_parser('train', help='Run population training')
    t.add_argument('--pop', type=int, default=16)
    t.add_argument('--episodes', type=int, default=50000)
    t.add_argument('--hidden', type=int, default=128)
    t.add_argument('--board', type=int, default=20)
    t.add_argument('--max_steps', type=int, default=400)
    t.add_argument('--traj_len', type=int, default=32)
    t.add_argument('--pbt_every', type=int, default=500)
    t.add_argument('--eval_every', type=int, default=1000)
    t.add_argument('--log_every', type=int, default=100)
    t.add_argument('--seed', type=int, default=42)

    # eval
    e = sub.add_parser('eval', help='Evaluate a model')
    e.add_argument('model')
    e.add_argument('--episodes', type=int, default=200)

    # duel
    d = sub.add_parser('duel', help='Head-to-head duel')
    d.add_argument('model_a')
    d.add_argument('model_b')
    d.add_argument('--episodes', type=int, default=200)

    # league
    l = sub.add_parser('league', help='Round-robin tournament')
    l.add_argument('--dir', default=str(MODELS_DIR))
    l.add_argument('--episodes', type=int, default=100)

    # archive
    a = sub.add_parser('archive', help='View MAP-Elites archive')
    a.add_argument('--path', default=None)

    args = p.parse_args()

    if not EVO_BIN.exists():
        print(f"ERROR: snake_evo binary not found at {EVO_BIN}")
        print("Compile first: clang++ -O3 -std=c++17 -march=armv8.4-a snake_evo.cpp -o snake_evo")
        sys.exit(1)

    if args.cmd == 'train':
        run_training(args)
    elif args.cmd == 'eval':
        run_eval(args.model, args.episodes)
    elif args.cmd == 'duel':
        run_duel(args.model_a, args.model_b, args.episodes)
    elif args.cmd == 'league':
        run_league(args.dir, args.episodes)
    elif args.cmd == 'archive':
        view_archive(args.path)
    else:
        p.print_help()


if __name__ == '__main__':
    main()
