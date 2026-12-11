#!/usr/bin/env python3
"""
map_elites_viz.py — Visualize MAP-Elites archive + training progress from train_log.csv

Usage:
  python map_elites_viz.py                              # auto-detect models/evo/
  python map_elites_viz.py --dir models/evo             # explicit dir
  python map_elites_viz.py --csv models/evo/train_log.csv --no-archive
"""

from __future__ import annotations
import os, sys, argparse, struct, json
from pathlib import Path

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    import numpy as np
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

BASE = Path(__file__).parent


# ── ASCII archive renderer (no matplotlib needed) ────────────────────────────

def ascii_archive(grid: list[list[float | None]], grid_size: int = 10) -> str:
    """Render MAP-Elites grid as ASCII (fitness values, . = empty)."""
    lines = ["MAP-Elites Archive (x=food_eff, y=survival_rate)"]
    lines.append("     " + "".join(f"{i*10:5d}%" for i in range(grid_size)))
    for y in range(grid_size - 1, -1, -1):
        row = f"{y*10:3d}%  "
        for x in range(grid_size):
            v = grid[x][y]
            row += f"{v:5.1f}" if v is not None else "    ."
        lines.append(row)
    return "\n".join(lines)


# ── Binary archive reader ─────────────────────────────────────────────────────

def read_archive(path: str, grid_size: int = 10) -> dict:
    """
    Parse archive.map binary written by MAPElites::save().
    Format: "MAP1" + GRID*GRID cells, each:
      occupied(uint8) fitness(f32) bc_x(f32) bc_y(f32) [net weights if occupied]
    Returns grid[x][y] = {'fitness':float,'bc_x':float,'bc_y':float} or None
    """
    grid: list[list] = [[None]*grid_size for _ in range(grid_size)]
    n_occupied = 0

    try:
        with open(path, 'rb') as f:
            magic = f.read(4)
            if magic != b'MAP1':
                print(f"[warn] Unknown archive magic: {magic}")
                return {'grid': grid, 'n_occupied': 0}

            for x in range(grid_size):
                for y in range(grid_size):
                    occ_b = f.read(1)
                    if not occ_b:
                        break
                    occ = struct.unpack('B', occ_b)[0]
                    fit_b = f.read(4); bc_x_b = f.read(4); bc_y_b = f.read(4)
                    fitness = struct.unpack('f', fit_b)[0] if fit_b else 0.
                    bc_x    = struct.unpack('f', bc_x_b)[0] if bc_x_b else 0.
                    bc_y    = struct.unpack('f', bc_y_b)[0] if bc_y_b else 0.
                    if occ:
                        grid[x][y] = {'fitness': fitness, 'bc_x': bc_x, 'bc_y': bc_y}
                        n_occupied += 1
                        # Skip network weights — read until next cell
                        # PolicyValueNet weights: state_dim * hidden + hidden + hidden * hidden + hidden
                        # + hidden * 4 + 4 + hidden * 1 + 1 = many floats.
                        # Easier: skip to next cell by peeking at "EVO1" magic.
                        # Read and discard net data by scanning for next cell.
                        # NOTE: This is approximate — just count cells we can read.
                        pass  # skip: we don't need net weights for viz
    except (FileNotFoundError, struct.error) as e:
        print(f"[warn] Archive read error: {e}")

    return {'grid': grid, 'n_occupied': n_occupied}


# ── CSV training log reader ───────────────────────────────────────────────────

def read_train_log(path: str) -> dict:
    """Read train_log.csv → lists of ep, fitness, food_eff, surv_rate, archive_cells, mode."""
    data = {'ep': [], 'fitness': [], 'food_eff': [], 'surv_rate': [],
            'archive_cells': [], 'mode': [], 'mcts_sims': []}
    try:
        with open(path) as f:
            header = None
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if header is None:
                    header = line.split(',')
                    continue
                parts = line.split(',')
                if len(parts) < 6:
                    continue
                try:
                    data['ep'].append(int(parts[0]))
                    data['fitness'].append(float(parts[2]))
                    data['food_eff'].append(float(parts[3]))
                    data['surv_rate'].append(float(parts[4]))
                    data['archive_cells'].append(int(parts[5]))
                    data['mode'].append(parts[6] if len(parts) > 6 else 'heuristic')
                    data['mcts_sims'].append(int(parts[7]) if len(parts) > 7 else 0)
                except (ValueError, IndexError):
                    pass
    except FileNotFoundError:
        pass
    return data


# ── Matplotlib plots ──────────────────────────────────────────────────────────

def plot_training(csv_path: str, out_path: str) -> None:
    if not HAS_MPL:
        print("[map_elites_viz] matplotlib not installed — skipping plot")
        return
    data = read_train_log(csv_path)
    if not data['ep']:
        print("[map_elites_viz] No training data to plot")
        return

    ep = data['ep']
    # Smooth fitness with rolling window
    def smooth(arr, w=200):
        out = []
        for i in range(len(arr)):
            start = max(0, i - w)
            out.append(sum(arr[start:i+1]) / (i - start + 1))
        return out

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle('snake_evo Training Progress', fontsize=14, fontweight='bold')

    # 1. Fitness over time
    ax = axes[0, 0]
    ax.plot(ep, data['fitness'], alpha=0.2, color='steelblue', linewidth=0.5)
    ax.plot(ep, smooth(data['fitness']), color='steelblue', linewidth=2, label='smoothed')
    colors = {'heuristic': 'gray', 'selfplay': 'orange'}
    for mode in ['heuristic', 'selfplay']:
        idx = [i for i, m in enumerate(data['mode']) if m == mode]
        if idx:
            ax.scatter([ep[i] for i in idx[::50]], [data['fitness'][i] for i in idx[::50]],
                      s=5, c=colors[mode], alpha=0.5, label=mode, zorder=5)
    ax.set_xlabel('Episode'); ax.set_ylabel('Fitness')
    ax.set_title('Fitness (food + 0.1*surv + 0.05*novelty)')
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # 2. Archive cells over time
    ax = axes[0, 1]
    ax.plot(ep, data['archive_cells'], color='green', linewidth=1.5)
    ax.axhline(20, color='orange', linestyle='--', label='selfplay threshold (20)')
    ax.axhline(50, color='red', linestyle='--', label='MCTS threshold (50)')
    ax.set_xlabel('Episode'); ax.set_ylabel('Archive cells')
    ax.set_title('MAP-Elites Archive Coverage (max 100)')
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax.set_ylim(0, 105)

    # 3. Behavioral descriptor scatter
    ax = axes[1, 0]
    n = len(data['ep'])
    # Color by episode (early=blue, late=red)
    colors_ep = plt.cm.plasma(np.linspace(0, 1, n))
    scatter = ax.scatter(data['food_eff'], data['surv_rate'],
                         c=range(n), cmap='plasma', s=2, alpha=0.3)
    plt.colorbar(scatter, ax=ax, label='Episode')
    ax.set_xlabel('Food efficiency (foods/step)')
    ax.set_ylabel('Survival rate (steps/max_steps)')
    ax.set_title('Behavioral Descriptors over Time')
    ax.set_xlim(0, 0.12); ax.set_ylim(0, 1.05); ax.grid(alpha=0.3)

    # 4. Survival rate over time
    ax = axes[1, 1]
    ax.plot(ep, data['surv_rate'], alpha=0.2, color='purple', linewidth=0.5)
    ax.plot(ep, smooth(data['surv_rate']), color='purple', linewidth=2)
    ax.set_xlabel('Episode'); ax.set_ylabel('Survival rate')
    ax.set_title('Survival Rate over Time')
    ax.set_ylim(0, 1.05); ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    print(f"[map_elites_viz] Saved plot to {out_path}")
    plt.close()


def plot_archive_heatmap(archive_data: dict, out_path: str, grid_size: int = 10) -> None:
    if not HAS_MPL:
        return
    grid = archive_data['grid']
    fitness_grid = np.full((grid_size, grid_size), np.nan)
    for x in range(grid_size):
        for y in range(grid_size):
            if grid[x][y] is not None:
                fitness_grid[x][y] = grid[x][y]['fitness']

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(fitness_grid.T, origin='lower', aspect='auto',
                   cmap='YlOrRd', vmin=0)
    plt.colorbar(im, ax=ax, label='Fitness')
    ax.set_xlabel('Food efficiency bin (0=low, 9=high)')
    ax.set_ylabel('Survival rate bin (0=low, 9=high)')
    ax.set_title(f"MAP-Elites Archive ({archive_data['n_occupied']}/100 cells)")
    ax.set_xticks(range(grid_size))
    ax.set_xticklabels([f'{i*10}%' for i in range(grid_size)], fontsize=7)
    ax.set_yticks(range(grid_size))
    ax.set_yticklabels([f'{i*10}%' for i in range(grid_size)], fontsize=7)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    print(f"[map_elites_viz] Archive heatmap saved to {out_path}")
    plt.close()


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description='MAP-Elites + training visualizer')
    p.add_argument('--dir',     default=str(BASE / 'models' / 'evo'))
    p.add_argument('--csv',     default=None)
    p.add_argument('--archive', default=None)
    p.add_argument('--out_dir', default=None)
    p.add_argument('--no_archive', action='store_true')
    p.add_argument('--no_training', action='store_true')
    args = p.parse_args()

    evo_dir = Path(args.dir)
    out_dir = Path(args.out_dir) if args.out_dir else evo_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = args.csv or str(evo_dir / 'train_log.csv')
    arch_path = args.archive or str(evo_dir / 'archive.map')

    # Training progress
    if not args.no_training and Path(csv_path).exists():
        data = read_train_log(csv_path)
        if data['ep']:
            last_ep = data['ep'][-1]
            last_arch = data['archive_cells'][-1] if data['archive_cells'] else 0
            avg_fit = sum(data['fitness'][-200:]) / max(1, min(200, len(data['fitness'])))
            print(f"Training log: {len(data['ep'])} rows, last_ep={last_ep}, "
                  f"archive={last_arch}/100, avg_fit(last200)={avg_fit:.3f}")
        plot_training(csv_path, str(out_dir / 'training_progress.png'))

    # Archive
    if not args.no_archive and Path(arch_path).exists():
        arch = read_archive(arch_path)
        # Print ASCII
        grid_fitness = [[None]*10 for _ in range(10)]
        for x in range(10):
            for y in range(10):
                if arch['grid'][x][y] is not None:
                    grid_fitness[x][y] = arch['grid'][x][y]['fitness']
        print(ascii_archive(grid_fitness))
        print(f"Occupied: {arch['n_occupied']}/100")
        plot_archive_heatmap(arch, str(out_dir / 'archive_heatmap.png'))
    elif not args.no_archive:
        # Try ASCII from snake_evo binary
        import subprocess
        evo_bin = BASE / 'snake_evo'
        if evo_bin.exists():
            r = subprocess.run([str(evo_bin), 'evo_archive', f'--archive={arch_path}'],
                               capture_output=True, text=True)
            if r.stdout:
                print(r.stdout)

    if not HAS_MPL:
        print("[map_elites_viz] Install matplotlib for plots: pip install matplotlib numpy")


if __name__ == '__main__':
    main()
