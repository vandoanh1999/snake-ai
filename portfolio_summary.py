#!/usr/bin/env python3
"""
portfolio_summary.py — Tạo tóm tắt kết quả để dùng cho LinkedIn / CV / GitHub.

Đọc data/tournament_results.json và in ra:
  1. Markdown table cho README
  2. LinkedIn-ready paragraph (English)
  3. CV bullet points (English)

Usage:
  python portfolio_summary.py
  python portfolio_summary.py --lang vn    # tiếng Việt
"""
import os, sys, json, argparse

BASE     = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data")
RESULTS  = os.path.join(DATA_DIR, "tournament_results.json")


def load_results():
    if not os.path.exists(RESULTS):
        print(f"[ERROR] Chưa có kết quả. Chạy: python tournament_evolution.py --games 200")
        sys.exit(1)
    with open(RESULTS) as f:
        return json.load(f)


def gen_markdown_table(r):
    vs_ref = r.get("vs_reference", {})
    if not vs_ref:
        return ""

    rows = []
    for agent, refs in sorted(vs_ref.items()):
        wr_rand = refs.get("random", {}).get("wr1", 0) * 100
        wr_hung = refs.get("hungry", {}).get("wr1", 0) * 100
        wr_def  = refs.get("defensive", {}).get("wr1", 0) * 100
        rows.append((agent, wr_rand, wr_hung, wr_def))

    rows.sort(key=lambda x: x[1])
    lines = [
        "| Agent     | vs Random | vs Hungry BFS | vs Defensive FF |",
        "|-----------|----------:|-------------:|----------------:|",
    ]
    for agent, rr, rh, rd in rows:
        lines.append(f"| {agent:<9} | {rr:>8.1f}% | {rh:>11.1f}% | {rd:>14.1f}% |")
    return "\n".join(lines)


def gen_cross_gen_ascii(r):
    cg = r.get("cross_gen", {})
    if not cg:
        return ""
    gens = sorted(cg.keys())
    col_w = 8
    out = []
    hdr = f"{'':12}" + "".join(f"{g:>{col_w}}" for g in gens)
    out.append(hdr)
    out.append("─" * len(hdr))
    for g1 in gens:
        row = f"{g1:<12}"
        for g2 in gens:
            if g1 == g2:
                row += f"{'—':>{col_w}}"
            else:
                wr = cg.get(g1, {}).get(g2, {}).get("wr1", 0) * 100
                row += f"{wr:>{col_w-1}.1f}%"
        out.append(row)
    return "\n".join(out)


def gen_linkedin_post(r):
    vs_ref = r.get("vs_reference", {})
    cg     = r.get("cross_gen", {})
    meta   = r.get("meta", {})

    # Find best agent vs random
    best_vs_rand = max(vs_ref.items(), key=lambda x: x[1].get("random", {}).get("wr1", 0))
    wr_rand = best_vs_rand[1]["random"]["wr1"] * 100

    # gen evolution
    evo_txt = ""
    if "gen9" in cg and "gen6" in cg.get("gen9", {}):
        wr69 = cg["gen9"]["gen6"]["wr1"] * 100
        evo_txt = f" After multi-generation training, gen9 beats gen6 by {wr69:.0f}% in head-to-head."

    text = f"""I built a complete Deep Reinforcement Learning system for multi-agent Snake — entirely in C++, running on my Android phone.

No PyTorch. No TensorFlow. Just raw C++ implementing:
• DQN (Deep Q-Network) from scratch
• Adam optimizer with hand-written backpropagation
• Experience Replay + Target Network
• EWC (Elastic Weight Consolidation) for continual learning
• Flood-fill state encoding for spatial awareness

The agent runs on a Snapdragon 7+ Gen 2 (ARM64) via Termux — no cloud, no GPU.

Results after {meta.get('n_games_per_duel', 200)} games per matchup:
→ Best agent wins {wr_rand:.0f}% of games vs random baseline.{evo_txt}
→ Inference: 0.009ms/agent via ctypes bridge (1,370× faster than subprocess).

The project includes a 12-snake arena with real-time curses visualization, and a continual self-play league that automatically trains new generations.

If you're working on on-device ML, edge AI, or multi-agent systems — I'd love to connect.

#ReinforcementLearning #CPlusPlus #OnDeviceML #EdgeAI #AIEngineer #OpenToWork"""

    return text


def gen_cv_bullets(r):
    vs_ref = r.get("vs_reference", {})
    cg     = r.get("cross_gen", {})

    best_vs_rand = max(vs_ref.items(), key=lambda x: x[1].get("random",{}).get("wr1",0))
    wr_rand = best_vs_rand[1]["random"]["wr1"] * 100

    evo_line = ""
    if "gen9" in cg and "gen6" in cg.get("gen9", {}):
        wr = cg["gen9"]["gen6"]["wr1"] * 100
        evo_line = f"\n  • Demonstrated progressive improvement: gen9 beats gen6 at {wr:.0f}% win rate after multi-gen self-play training."

    text = f"""Snake AI — Deep Q-Network from Scratch (Personal Project, 2025–2026)
  • Implemented complete DQN pipeline in C++ (~1,500 lines): MLP forward/backward pass,
    Adam optimizer, experience replay buffer, target network, epsilon-greedy exploration.
  • Designed 27-dimensional state encoder with flood-fill spatial reasoning and multi-agent
    enemy awareness features.
  • Achieved 1,370× inference speedup ({'>'}0.009ms/agent) by replacing subprocess IPC with
    a ctypes-based C shared library bridge.
  • Built 12-agent competitive arena (Battlesnake Standard rules) with curses visualization
    and round-robin tournament system.
  • Implemented EWC (Elastic Weight Consolidation) to prevent catastrophic forgetting during
    continual fine-tuning across generations.{evo_line}
  • Best agent achieves {wr_rand:.0f}% win rate vs random baseline; system runs entirely on
    ARM64 smartphone (Snapdragon 7+ Gen 2) via Android Termux — no cloud or GPU required.
  • Tech: C++17, Python 3, ctypes, Battlesnake protocol, ARM64/Android."""

    return text


def gen_vn_summary(r):
    vs_ref = r.get("vs_reference", {})
    cg     = r.get("cross_gen", {})

    best_rand = max(vs_ref.items(), key=lambda x: x[1].get("random",{}).get("wr1",0))
    wr = best_rand[1]["random"]["wr1"] * 100

    evo = ""
    if "gen9" in cg and "gen6" in cg.get("gen9", {}):
        w69 = cg["gen9"]["gen6"]["wr1"] * 100
        evo = f"\n• Gen9 đánh bại gen6 với tỷ lệ {w69:.0f}% qua nhiều vòng self-play."

    return f"""DỰ ÁN: Snake AI — DQN from scratch trên điện thoại Android

• Tự viết toàn bộ DQN bằng C++: forward/backward pass, Adam optimizer,
  experience replay, target network, EWC regularization.
• State 27 chiều với flood-fill + thông tin kẻ thù.
• Inference 0.009ms/agent qua ctypes bridge (nhanh hơn subprocess 1,370×).
• Arena 12 rắn thực chiến (Battlesnake Standard rules), visualization curses.
• Continual league tự động sinh thế hệ mới qua self-play.{evo}
• Win rate cao nhất: {wr:.0f}% vs random. Chạy hoàn toàn trên ARM64, không cloud, không GPU.
• Công nghệ: C++17, Python 3, ctypes, ARM64/Android/Termux."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["en", "vn"], default="en")
    args = ap.parse_args()

    r = load_results()
    meta = r.get("meta", {})
    print(f"\n{'═'*65}")
    print(f"  PORTFOLIO SUMMARY  |  {meta.get('timestamp','')}")
    print(f"{'═'*65}\n")

    if args.lang == "vn":
        print("── TÓM TẮT TIẾNG VIỆT ─────────────────────────────────────\n")
        print(gen_vn_summary(r))
    else:
        print("── MARKDOWN TABLE (paste vào README) ───────────────────────\n")
        print(gen_markdown_table(r))

        print("\n── CROSS-GEN MATRIX ────────────────────────────────────────\n")
        print(gen_cross_gen_ascii(r))

        print("\n── LINKEDIN POST (copy-paste ready) ────────────────────────\n")
        print(gen_linkedin_post(r))

        print("\n── CV / RESUME BULLET POINTS ───────────────────────────────\n")
        print(gen_cv_bullets(r))

    print(f"\n{'═'*65}\n")


if __name__ == "__main__":
    main()
