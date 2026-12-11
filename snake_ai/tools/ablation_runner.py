#!/usr/bin/env python3
"""
ablation_runner.py — Run ablation experiments for snake_evo.

Each ablation runs evo_train with different configs and compares
final eval_r + archive coverage.

Usage:
  python ablation_runner.py                    # run all ablations
  python ablation_runner.py --only ppo_vs_a2c  # run one
  python ablation_runner.py --dry_run          # print configs only
  python ablation_runner.py --results          # print existing results
"""

from __future__ import annotations
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path

BASE = Path(__file__).parent.parent  # repo root
EVO_BIN = BASE / "snake_evo"
RESULTS_FILE = BASE / "logs" / "ablation_results.json"

# ── Ablation configs ───────────────────────────────────────────────────────────

ABLATIONS: list[dict] = [
    {
        "name": "baseline_ppo",
        "desc": "Baseline: PPO, 48-dim, selfplay, MAP-Elites novelty",
        "args": {
            "pop": 8, "episodes": 30000, "hidden": 128, "board": 20,
            "max_steps": 400, "pbt_every": 500, "eval_every": 5000,
            "log_every": 1000, "seed": 42,
        },
    },
    {
        "name": "no_novelty",
        "desc": "Ablation: disable novelty bonus (fitness = food + 0.1*surv only)",
        "args": {
            "pop": 8, "episodes": 30000, "hidden": 128, "board": 20,
            "max_steps": 400, "pbt_every": 500, "eval_every": 5000,
            "log_every": 1000, "seed": 42, "novelty_coef": 0.0,
        },
    },
    {
        "name": "no_selfplay",
        "desc": "Ablation: disable self-play curriculum (heuristic opponents only)",
        "args": {
            "pop": 8, "episodes": 30000, "hidden": 128, "board": 20,
            "max_steps": 400, "pbt_every": 500, "eval_every": 5000,
            "log_every": 1000, "seed": 42, "selfplay_start": 999999,
        },
    },
    {
        "name": "small_pop",
        "desc": "Ablation: population size 4 vs 8",
        "args": {
            "pop": 4, "episodes": 30000, "hidden": 128, "board": 20,
            "max_steps": 400, "pbt_every": 500, "eval_every": 5000,
            "log_every": 1000, "seed": 42,
        },
    },
    {
        "name": "small_hidden",
        "desc": "Ablation: hidden=64 vs 128",
        "args": {
            "pop": 8, "episodes": 30000, "hidden": 64, "board": 20,
            "max_steps": 400, "pbt_every": 500, "eval_every": 5000,
            "log_every": 1000, "seed": 42,
        },
    },
]

# ── Helpers ───────────────────────────────────────────────────────────────────

def load_results() -> dict:
    if RESULTS_FILE.exists():
        return json.loads(RESULTS_FILE.read_text())
    return {}


def save_results(results: dict) -> None:
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(results, indent=2))


def parse_log(log: str) -> dict:
    """Extract final eval_r, archive count, training time from log text."""
    best_eval = -1e9
    archive = 0
    elapsed = 0.0
    for line in log.splitlines():
        m = re.search(r'\[EVAL ep=\d+\] best_agent=\d+ eval_r=([\d.]+)', line)
        if m:
            v = float(m.group(1))
            if v > best_eval:
                best_eval = v
        m = re.search(r'archive=(\d+)/100', line)
        if m:
            archive = max(archive, int(m.group(1)))
        m = re.search(r'\[ep=\s*\d+\s+([\d.]+)s\]', line)
        if m:
            elapsed = float(m.group(1))
    return {"best_eval_r": best_eval, "archive": archive, "elapsed_s": elapsed}


def run_ablation(abl: dict, out_dir: str, timeout_s: int = 1800) -> dict:
    """Run one ablation config, return parsed results."""
    args = abl["args"]
    cmd = [str(EVO_BIN), "evo_train", f"--out_dir={out_dir}"]
    for k, v in args.items():
        cmd.append(f"--{k}={v}")

    print(f"\n[ablation] Running: {abl['name']}")
    print(f"  {abl['desc']}")
    print(f"  cmd: {' '.join(cmd[2:])}")

    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           cwd=str(BASE), timeout=timeout_s)
        log = r.stderr
    except subprocess.TimeoutExpired:
        print(f"  TIMEOUT after {timeout_s}s")
        log = ""
    dt = time.time() - t0

    parsed = parse_log(log)
    parsed["wall_time_s"] = round(dt, 1)
    return parsed


# ── Main ──────────────────────────────────────────────────────────────────────

def cmd_results(args):
    results = load_results()
    if not results:
        print("No results yet. Run: python ablation_runner.py")
        return

    print(f"\n{'Name':<20} {'best_eval_r':>12} {'archive':>8} {'time(s)':>9}  Description")
    print("-" * 80)
    for name, r in sorted(results.items(), key=lambda x: -x[1].get("best_eval_r", -1e9)):
        abl = next((a for a in ABLATIONS if a["name"] == name), {"desc": "?"})
        print(f"{name:<20} {r.get('best_eval_r', '?'):>12.2f} "
              f"{r.get('archive', '?'):>8} {r.get('wall_time_s', '?'):>9.1f}  "
              f"{abl['desc'][:40]}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", default=None, help="Run only this ablation name")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--results", action="store_true", help="Print existing results")
    p.add_argument("--timeout", type=int, default=1800, help="Timeout per run (s)")
    args = p.parse_args()

    if args.results:
        cmd_results(args)
        return

    if not EVO_BIN.exists():
        print(f"ERROR: snake_evo not found at {EVO_BIN}")
        sys.exit(1)

    ablations = ABLATIONS
    if args.only:
        ablations = [a for a in ABLATIONS if a["name"] == args.only]
        if not ablations:
            print(f"Unknown ablation: {args.only}")
            print(f"Available: {[a['name'] for a in ABLATIONS]}")
            sys.exit(1)

    results = load_results()

    for abl in ablations:
        name = abl["name"]
        out_dir = str(BASE / "models" / "ablation" / name)
        os.makedirs(out_dir, exist_ok=True)

        if args.dry_run:
            print(f"[dry] {name}: {abl['desc']}")
            print(f"      args: {abl['args']}")
            continue

        r = run_ablation(abl, out_dir, timeout_s=args.timeout)
        results[name] = r
        save_results(results)
        print(f"  → best_eval_r={r['best_eval_r']:.2f}  archive={r['archive']}/100  "
              f"time={r['wall_time_s']:.0f}s")

    if not args.dry_run:
        print("\n=== ABLATION SUMMARY ===")
        cmd_results(args)


if __name__ == "__main__":
    main()
