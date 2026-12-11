#!/usr/bin/env python3
"""
render_demo.py — Render a snake_evo battle as an animated GIF.

Usage:
  python tools/render_demo.py                              # 6 RL vs 6 bots
  python tools/render_demo.py --model=models/best.evo
  python tools/render_demo.py --out=docs/demo.gif --seed=7
"""

from __future__ import annotations
import argparse
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import to_rgba
from PIL import Image
import io

REPO = Path(__file__).parent.parent
EVO_BIN = REPO / "snake_evo"

# 12 distinct colors: first 6 = RL (warm), last 6 = Bot (cool)
SNAKE_COLORS = [
    # RL agents — warm tones
    "#FF4B4B", "#FF8C00", "#FFD700", "#ADFF2F", "#00FA9A", "#00BFFF",
    # Bot agents — cool/muted tones
    "#6A5ACD", "#708090", "#2F4F4F", "#8B4513", "#696969", "#4B0082",
]
FOOD_COLOR   = "#FFFFFF"
BG_COLOR     = "#0d1117"
GRID_COLOR   = "#21262d"
HEAD_SCALE   = 1.0   # head cell is full size
BODY_SCALE   = 0.78  # body cells slightly smaller


def run_replay(model_path: str, rl_count: int, board: int,
               seed: int, max_steps: int) -> list[dict]:
    cmd = [str(EVO_BIN), "evo_replay"]
    if model_path:
        cmd.append(model_path)
    cmd += [f"--rl_count={rl_count}", f"--board={board}",
            f"--seed={seed}", f"--max_steps={max_steps}"]

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, text=True)
    frames = []
    for line in proc.stdout:
        line = line.strip()
        if not line:
            continue
        try:
            frames.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    proc.wait()
    return frames


def render_frame(state: dict, meta: dict, fig, ax) -> Image.Image:
    H = meta["board_h"]
    W = meta["board_w"]
    rl_count = meta["rl_count"]

    ax.cla()
    ax.set_facecolor(BG_COLOR)
    ax.set_xlim(-0.5, W - 0.5)
    ax.set_ylim(-0.5, H - 0.5)
    ax.set_aspect("equal")
    ax.axis("off")

    # Grid lines
    for x in range(W):
        ax.axvline(x - 0.5, color=GRID_COLOR, linewidth=0.3, zorder=0)
    for y in range(H):
        ax.axhline(y - 0.5, color=GRID_COLOR, linewidth=0.3, zorder=0)

    # Food
    for fr, fc in state.get("food", []):
        circle = plt.Circle((fc, H - 1 - fr), 0.25, color=FOOD_COLOR, zorder=3)
        ax.add_patch(circle)

    # Snakes
    for idx, body in enumerate(state.get("snakes", [])):
        if not body:
            continue
        color = SNAKE_COLORS[idx % len(SNAKE_COLORS)]
        is_rl = idx < rl_count

        for seg_i, (r, c) in enumerate(body):
            is_head = (seg_i == 0)
            scale = HEAD_SCALE if is_head else BODY_SCALE
            half = scale * 0.5
            x = c - half
            y = (H - 1 - r) - half
            alpha = 1.0 if is_head else 0.75
            # RL agents get a bright border, bots get none
            ec = "white" if (is_head and is_rl) else "none"
            lw = 1.5 if (is_head and is_rl) else 0
            rect = patches.FancyBboxPatch(
                (x, y), scale, scale,
                boxstyle="round,pad=0.05",
                facecolor=color, edgecolor=ec,
                linewidth=lw, alpha=alpha, zorder=2,
            )
            ax.add_patch(rect)

    # Step counter
    step = state.get("step", 0)
    alive = sum(1 for b in state.get("snakes", []) if b)
    rl_alive = sum(1 for i, b in enumerate(state.get("snakes", [])) if b and i < rl_count)
    bot_alive = alive - rl_alive
    label = f"step {step:3d}  RL:{rl_alive}  Bot:{bot_alive}"
    ax.text(0.01, 0.99, label, transform=ax.transAxes,
            color="white", fontsize=7, va="top",
            fontfamily="monospace",
            bbox=dict(facecolor=BG_COLOR, alpha=0.6, pad=2, edgecolor="none"))

    # Legend (first frame only)
    if step == 0:
        ax.text(0.99, 0.99, "■ RL agent   ■ Bot",
                transform=ax.transAxes,
                color="#aaaaaa", fontsize=6, va="top", ha="right",
                fontfamily="monospace")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=90,
                facecolor=BG_COLOR, bbox_inches="tight", pad_inches=0.05)
    buf.seek(0)
    return Image.open(buf).copy()


def make_gif(frames: list[dict], meta: dict, out_path: str,
             fps: int = 10, skip: int = 2) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    fig.patch.set_facecolor(BG_COLOR)

    state_frames = [f for f in frames if f.get("type") == "state"]
    # Sample every `skip` frames to keep GIF size reasonable
    state_frames = state_frames[::skip]

    if not state_frames:
        print("No frames to render.", file=sys.stderr)
        return

    images = []
    total = len(state_frames)
    for i, sf in enumerate(state_frames):
        img = render_frame(sf, meta, fig, ax)
        images.append(img)
        if (i + 1) % 20 == 0 or i == total - 1:
            print(f"  Rendered {i+1}/{total} frames...", end="\r")
    print()
    plt.close(fig)

    duration_ms = int(1000 / fps * skip)
    images[0].save(
        out_path,
        save_all=True,
        append_images=images[1:],
        loop=0,
        duration=duration_ms,
        optimize=False,
    )
    size_kb = Path(out_path).stat().st_size // 1024
    print(f"Saved {out_path} ({size_kb} KB, {len(images)} frames @ {fps}fps)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model",     default="models/best.evo")
    p.add_argument("--out",       default="docs/demo.gif")
    p.add_argument("--rl_count",  type=int, default=6)
    p.add_argument("--board",     type=int, default=20)
    p.add_argument("--seed",      type=int, default=42)
    p.add_argument("--max_steps", type=int, default=300)
    p.add_argument("--fps",       type=int, default=12)
    p.add_argument("--skip",      type=int, default=2,
                   help="Render every Nth frame (reduce GIF size)")
    args = p.parse_args()

    if not EVO_BIN.exists():
        print(f"ERROR: {EVO_BIN} not found. Run: make build", file=sys.stderr)
        sys.exit(1)

    model = args.model if Path(args.model).exists() else ""
    if not model:
        print(f"WARNING: {args.model} not found, using random weights", file=sys.stderr)

    print(f"Running game: rl_count={args.rl_count}, board={args.board}, "
          f"seed={args.seed}, max_steps={args.max_steps}")
    frames = run_replay(model, args.rl_count, args.board,
                        args.seed, args.max_steps)

    meta = next((f for f in frames if f.get("type") == "meta"), {})
    if not meta:
        print("ERROR: no meta frame from snake_evo", file=sys.stderr)
        sys.exit(1)

    total_steps = next((f["steps"] for f in frames if f.get("type") == "done"), "?")
    print(f"Game ended at step {total_steps}. Rendering GIF...")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    make_gif(frames, meta, args.out, fps=args.fps, skip=args.skip)


if __name__ == "__main__":
    main()
