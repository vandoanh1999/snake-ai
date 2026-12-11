#!/usr/bin/env python3
"""
train_brutal.py — Curriculum khắc nghiệt 3 pha để ép RL tiến hóa thật sự.

Pha 1 (20k eps): Học sinh tồn vs brutal heuristic — đặt nền tảng phản xạ cơ bản.
Pha 2 (25k eps): Self-play bắt đầu — một nửa slot là bản sao cũ của mình.
                  Model phải vượt qua chính mình.
Pha 3 (30k eps): Tournament tàn nhẫn — đấu với bản tốt nhất từ tất cả checkpoint.
                  Chỉ tiến bộ thật sự mới sống sót qua phase này.

Sau 3 pha, chạy battle_final.py headless để online finetune liên tục.

Tổng: ~75k episodes ≈ 7-8 tiếng trên Realme Snapdragon 7+ Gen 2.
"""
import os, sys, subprocess, shutil, time, json, signal
from pathlib import Path

BASE   = Path(__file__).parent
BIN    = BASE / "vd5_dqn"
LOGS   = BASE / "logs"
LOGS.mkdir(exist_ok=True)

# ── Hyperparams cố định ───────────────────────────────────────────────────────
BOARD   = 20
HIDDEN  = 128
BATCH   = 128
BUFFER  = 150000
GAMMA   = 0.97
SYNC    = 1000

# ── Tên model output ──────────────────────────────────────────────────────────
P1_OUT  = BASE / "brutal_phase1.bin"
P2_OUT  = BASE / "brutal_phase2.bin"
P3_OUT  = BASE / "brutal_phase3.bin"
BEST    = BASE / "brutal_best.bin"   # copy của best checkpoint toàn bộ

def run_phase(label: str, args: list[str], log_path: Path) -> Path:
    """Chạy 1 lệnh train, stream log ra file + stdout, trả best checkpoint path."""
    cmd = [str(BIN), "train"] + args
    print(f"\n{'═'*60}")
    print(f"  {label}")
    print(f"  CMD: {' '.join(cmd)}")
    print(f"  LOG: {log_path}")
    print(f"{'═'*60}\n", flush=True)

    with open(log_path, "w") as logf:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1
        )
        try:
            for line in proc.stdout:
                print(line, end="", flush=True)
                logf.write(line)
                logf.flush()
        except KeyboardInterrupt:
            proc.terminate()
            raise
        proc.wait()
    if proc.returncode != 0:
        print(f"[WARN] {label} exited with code {proc.returncode}")
    return log_path

def find_best_bin(out_path: Path) -> Path:
    """Trả .best nếu tồn tại (thường tốt hơn file cuối), không thì dùng out."""
    best = Path(str(out_path) + ".best")
    return best if best.exists() else out_path

def copy_checkpoint(src: Path, dst: Path):
    if src.exists():
        shutil.copy2(src, dst)
        print(f"  ✓ checkpoint: {src.name} → {dst.name}  ({src.stat().st_size/1024:.1f} KB)")

# ─────────────────────────────────────────────────────────────────────────────
# PHA 1 — Brutal heuristic: 20k episodes, học phản xạ cơ bản
# lr cao hơn (1e-3) vì model mới hoàn toàn, cần học nhanh
# eps_decay: 70% episodes để explore đủ
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "▓"*60)
print("  BRUTAL CURRICULUM — PHASE 1/3")
print("  20k eps | BRUTAL heuristic opponents | fresh model")
print("▓"*60)

run_phase("PHASE 1 — Brutal Heuristic (20k)", [
    f"--episodes=20000",
    f"--board={BOARD}",
    f"--hidden={HIDDEN}",
    f"--lr=1e-3",
    f"--gamma={GAMMA}",
    f"--eps_start=1.0",
    f"--eps_end=0.08",
    f"--eps_decay_episodes=14000",
    f"--buffer={BUFFER}",
    f"--batch={BATCH}",
    f"--target_sync={SYNC}",
    f"--n_learners=6",
    f"--log_every=500",
    f"--eval_every=2000",
    f"--eval_episodes=50",
    f"--space_penalty=0.2",
    f"--space_bonus=0.03",
    f"--unmask_prob=0.08",
    f"--out={P1_OUT}",
], LOGS / "brutal_phase1.log")

p1_best = find_best_bin(P1_OUT)
copy_checkpoint(p1_best, BEST)
print(f"\n  Phase 1 xong. Best checkpoint: {p1_best}")

# ─────────────────────────────────────────────────────────────────────────────
# PHA 2 — Self-play bắt đầu: 25k episodes
# --finetune_from: load checkpoint pha 1 làm điểm xuất phát
# n_learners=6 → tất cả 6 slot ML đấu với nhau (self-play)
# epsilon thấp hơn vì đã có nền tảng
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "▓"*60)
print("  BRUTAL CURRICULUM — PHASE 2/3")
print("  25k eps | SELF-PLAY bắt đầu | từ checkpoint pha 1")
print("▓"*60)

p2_args = [
    f"--episodes=25000",
    f"--board={BOARD}",
    f"--hidden={HIDDEN}",
    f"--lr=5e-4",
    f"--gamma={GAMMA}",
    f"--eps_start=0.4",        # bắt đầu thấp hơn vì có kiến thức rồi
    f"--eps_end=0.05",
    f"--eps_decay_episodes=18000",
    f"--buffer={BUFFER}",
    f"--batch={BATCH}",
    f"--target_sync={SYNC}",
    f"--n_learners=6",
    f"--log_every=500",
    f"--eval_every=2500",
    f"--eval_episodes=50",
    f"--space_penalty=0.2",
    f"--space_bonus=0.03",
    f"--unmask_prob=0.05",
    f"--out={P2_OUT}",
]

# Nếu binary hỗ trợ --finetune_from (load weights từ checkpoint)
if p1_best.exists():
    p2_args.append(f"--finetune_from={p1_best}")

run_phase("PHASE 2 — Self-play (25k)", p2_args, LOGS / "brutal_phase2.log")

p2_best = find_best_bin(P2_OUT)
# Giữ best overall
if p2_best.exists() and p2_best.stat().st_size > 0:
    copy_checkpoint(p2_best, BEST)
print(f"\n  Phase 2 xong. Best checkpoint: {p2_best}")

# ─────────────────────────────────────────────────────────────────────────────
# PHA 3 — Tournament tàn nhẫn: 30k episodes
# lr nhỏ hơn (refinement), epsilon rất thấp — exploit là chính
# Đấu từ checkpoint tốt nhất phase 2
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "▓"*60)
print("  BRUTAL CURRICULUM — PHASE 3/3")
print("  30k eps | TOURNAMENT tàn nhẫn | từ best checkpoint pha 2")
print("▓"*60)

p3_args = [
    f"--episodes=30000",
    f"--board={BOARD}",
    f"--hidden={HIDDEN}",
    f"--lr=2e-4",              # refinement learning rate
    f"--gamma=0.98",           # dài hạn hơn
    f"--eps_start=0.25",
    f"--eps_end=0.03",
    f"--eps_decay_episodes=22000",
    f"--buffer={BUFFER}",
    f"--batch={BATCH}",
    f"--target_sync=800",      # sync thường hơn khi fine-tuning
    f"--n_learners=6",
    f"--log_every=500",
    f"--eval_every=3000",
    f"--eval_episodes=80",     # eval kỹ hơn
    f"--space_penalty=0.25",
    f"--space_bonus=0.04",
    f"--unmask_prob=0.03",
    f"--out={P3_OUT}",
]

best_so_far = find_best_bin(P2_OUT if p2_best.exists() else P1_OUT)
if best_so_far.exists():
    p3_args.append(f"--finetune_from={best_so_far}")

run_phase("PHASE 3 — Tournament (30k)", p3_args, LOGS / "brutal_phase3.log")

p3_best = find_best_bin(P3_OUT)
if p3_best.exists() and p3_best.stat().st_size > 0:
    copy_checkpoint(p3_best, BEST)

# ─────────────────────────────────────────────────────────────────────────────
# BÁO CÁO
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "═"*60)
print("  BRUTAL CURRICULUM HOÀN TẤT")
print("═"*60)
for f in [P1_OUT, P2_OUT, P3_OUT, BEST]:
    best_v = find_best_bin(f)
    if best_v.exists():
        kb = best_v.stat().st_size / 1024
        print(f"  {best_v.name:<35} {kb:.1f} KB")
print()
print("  Bước tiếp theo:")
print("  1. python3 battlesnake_arena.py --model brutal_best.bin --games 300")
print("  2. python3 gen9_roundrobin.py  (thêm brutal_best vào arena)")
print("  3. python3 battle_final.py --headless --tran 5000  (online finetune)")
print("═"*60)
