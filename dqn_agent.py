#!/usr/bin/env python3
"""
dqn_agent.py — ctypes bridge cho libvd5.so (thay thế subprocess approach)
═══════════════════════════════════════════════════════════════════════════════

Thay thế toàn bộ cơ chế cũ:
  - Không còn SnakeStateEncoder (Python encoder 15 chiều đã xoá)
  - Không còn subprocess.run([vd5_dqn, 'infer', ...])
  - Thay bằng: ctypes → libvd5.so → vd5_step_all / vd5_encode

KIẾN TRÚC MỚI:
  board int8_t[400]: 0=rỗng, 1=thân rắn, 2=mồi
  heads int8_t[n*6]: (head_r, head_c, tail_r, tail_c, len_lo, len_hi) per snake
  vd5_step_all → 1 lần gọi duy nhất mỗi lượt cho tất cả rắn ML

KIỂM TRA AN TOÀN:
  Khi load lib, so schema_hash với VD5_SCHEMA_HASH_PY → raise ngay nếu lệch.
  Encoder C++ (vd5_encode_one) là nguồn sự thật duy nhất — không còn 2 bản.
"""

from __future__ import annotations

import ctypes
import os
import struct
import logging
from pathlib import Path
from typing import Sequence

logger = logging.getLogger("dqn_agent")

# ─────────────────────────────────────────────────────────────────────────────
# §0 — HẰNG SỐ SCHEMA (phải khớp VD5_SCHEMA_HASH trong vd5_capi_clean.cpp)
# ─────────────────────────────────────────────────────────────────────────────
# FNV-1a 32-bit của:
#   VD5STEP1:DIM=15:BOARD=20:ACT=4:
#   f=danger4_UDLR,food_dir4_UDLR,food_abs_dist_dr/B_dc/B,flood_cap40_UDLR,len_B2:
#   board=0_empty_1_body_2_food:
#   stride6=hr_hc_tr_tc_lo_hi:tail_own_excl_both
VD5_SCHEMA_HASH_PY: int = 0x2B1A4C8E  # hash cho format 27-dim (đổi từ 0x470A3937)

ACTIONS = ('U', 'D', 'L', 'R')
ACTION_IDX_TO_CHAR: dict[int, str] = {0: 'U', 1: 'D', 2: 'L', 3: 'R'}
ACTION_CHAR_TO_IDX: dict[str, int] = {'U': 0, 'D': 1, 'L': 2, 'R': 3}
STATE_DIM = 27        # was 15: thêm 12 chiều enemy info

# ─────────────────────────────────────────────────────────────────────────────
# §1 — NẠP libvd5.so (singleton — nạp 1 lần duy nhất)
# ─────────────────────────────────────────────────────────────────────────────
class VD5LibError(RuntimeError):
    """Lỗi liên quan đến libvd5.so (nạp thất bại, schema lệch, v.v.)"""


_lib: ctypes.CDLL | None = None


def _load_lib(so_path: str | None = None) -> ctypes.CDLL:
    global _lib
    if _lib is not None:
        return _lib

    if so_path is None:
        so_path = str(Path(__file__).parent / 'libvd5.so')

    if not os.path.exists(so_path):
        raise VD5LibError(
            f"Không tìm thấy libvd5.so tại {so_path}. "
            f"Biên dịch trước:\n"
            f"  clang++ -O3 -std=c++17 -shared -fPIC vd5_dqn.cpp -o libvd5.so"
        )

    lib = ctypes.CDLL(so_path)

    # ── Khai báo argtypes/restype đầy đủ ─────────────────────────────────
    lib.vd5_schema_hash.argtypes = []
    lib.vd5_schema_hash.restype  = ctypes.c_uint32

    lib.vd5_create.argtypes = [ctypes.c_char_p]
    lib.vd5_create.restype  = ctypes.c_void_p

    lib.vd5_destroy.argtypes = [ctypes.c_void_p]
    lib.vd5_destroy.restype  = None

    lib.vd5_config.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.vd5_config.restype = None

    lib.vd5_encode.argtypes = [
        ctypes.c_void_p,    # handle
        ctypes.c_char_p,    # board int8_t[400]
        ctypes.c_int,       # n_snakes
        ctypes.c_char_p,    # heads int8_t[n*6]
        ctypes.c_char_p,    # out_states float[n*15] — dùng char_p cho đơn giản
    ]
    lib.vd5_encode.restype = ctypes.c_int

    lib.vd5_step_all.argtypes = [
        ctypes.c_void_p,    # handle
        ctypes.c_char_p,    # board int8_t[400]
        ctypes.c_int,       # n_snakes
        ctypes.c_char_p,    # heads int8_t[n*6]
        ctypes.c_char_p,    # out_actions int8_t[n]
    ]
    lib.vd5_step_all.restype = ctypes.c_int

    # ── Kiểm tra schema hash TRƯỚC KHI làm bất cứ điều gì khác ──────────
    h = lib.vd5_schema_hash()
    if h != VD5_SCHEMA_HASH_PY:
        raise VD5LibError(
            f"Schema hash không khớp: lib=0x{h:08X} vs Python=0x{VD5_SCHEMA_HASH_PY:08X}. "
            f"Recompile libvd5.so và cập nhật VD5_SCHEMA_HASH_PY nếu đã đổi quy ước."
        )

    _lib = lib
    return lib


# ─────────────────────────────────────────────────────────────────────────────
# §2 — HELPER: xây board bytes và head bytes từ Python game state
# ─────────────────────────────────────────────────────────────────────────────
def build_board_bytes(snakes: Sequence, foods: Sequence, board_sz: int = 20) -> bytes:
    """
    Xây int8_t[board_sz*board_sz] từ trạng thái ván.

    snakes: list[list[(r,c)]] — snakes[i][0]=đầu, snakes[i][-1]=đuôi.
            snakes[i]=None hoặc [] → rắn đã chết, bỏ qua.
    foods:  list[(r,c)]

    Quy ước:
      0 = ô rỗng
      1 = thân rắn (bất kỳ, kể cả đuôi — đuôi riêng được loại trừ trong C)
      2 = mồi
    """
    buf = bytearray(board_sz * board_sz)  # 0 = rỗng

    for snake in snakes:
        if not snake:
            continue
        for cell in snake:
            idx = cell[0] * board_sz + cell[1]
            if 0 <= idx < len(buf):
                buf[idx] = 1

    for f in foods:
        idx = f[0] * board_sz + f[1]
        if 0 <= idx < len(buf):
            buf[idx] = 2  # mồi đè lên body nếu trùng (không xảy ra trong trận bình thường)

    return bytes(buf)


def build_head_bytes(snake: Sequence | None) -> bytes:
    """
    Đóng gói 6 byte thông tin cho 1 rắn:
      [0] head_r   (int8, -1=rắn chết)
      [1] head_c   (int8)
      [2] tail_r   (int8, -1 nếu dài=1 → không có đuôi tách biệt)
      [3] tail_c   (int8)
      [4] len_lo   (uint8, byte thấp độ dài)
      [5] len_hi   (uint8, byte cao độ dài)
    """
    if not snake:
        return bytes([0xFF, 0x00, 0xFF, 0x00, 0x00, 0x00])  # dead: head_r=-1

    head_r, head_c = snake[0][0], snake[0][1]
    length = len(snake)

    if length > 1:
        tail_r, tail_c = snake[-1][0], snake[-1][1]
    else:
        tail_r, tail_c = -1, 0  # không có đuôi tách biệt → không loại trừ ô nào

    return bytes([
        head_r  & 0xFF,
        head_c  & 0xFF,
        tail_r  & 0xFF,  # -1 → 0xFF
        tail_c  & 0xFF,
        length  & 0xFF,
        (length >> 8) & 0xFF,
    ])


def build_heads_bytes(snakes: Sequence, n_snakes: int) -> bytes:
    """Đóng gói heads cho n_snakes rắn liên tiếp (n_snakes * 6 bytes)."""
    parts = []
    for i in range(n_snakes):
        snake = snakes[i] if i < len(snakes) else None
        parts.append(build_head_bytes(snake))
    return b''.join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# §3 — VD5Handle: wrapper ctypes cho 1 model DQN
# ─────────────────────────────────────────────────────────────────────────────
class VD5Handle:
    """
    Handle ctypes cho 1 model DQN đã nạp vào libvd5.so.

    Dùng chung bởi nhiều agent nếu họ cùng model, hoặc mỗi agent 1 handle
    nếu họ có model riêng (đã finetune độc lập).

    Bộ đệm board/heads/actions được cấp phát 1 lần, tái dùng mỗi lượt —
    không cấp phát heap trong hot path.
    """

    def __init__(self, model_path: str, so_path: str | None = None):
        lib = _load_lib(so_path)
        h = lib.vd5_create(model_path.encode())
        if not h:
            raise VD5LibError(f"vd5_create thất bại với model: {model_path}")
        self._h   = h
        self._lib = lib
        self.model_path = model_path

        # Đọc config từ handle (không dùng hằng số Python trùng lặp)
        hid = ctypes.c_int(0)
        brd = ctypes.c_int(0)
        nsn = ctypes.c_int(0)
        lib.vd5_config(h, ctypes.byref(hid), ctypes.byref(brd), ctypes.byref(nsn))
        self.hidden       = hid.value
        self.board        = brd.value        # luôn là 20
        self.max_n_snakes = nsn.value        # luôn là 12

        # Bộ đệm cố định — cấp 1 lần, tái dùng mỗi lượt
        board_cells = self.board * self.board
        self._board_buf   = ctypes.create_string_buffer(board_cells)
        self._heads_buf   = ctypes.create_string_buffer(self.max_n_snakes * 6)
        self._actions_buf = ctypes.create_string_buffer(self.max_n_snakes)
        # out_states: float[max_n_snakes * STATE_DIM], chia sẻ qua ctypes char*
        self._states_buf  = ctypes.create_string_buffer(self.max_n_snakes * STATE_DIM * 4)

    def __del__(self) -> None:
        if self._h and self._lib:
            self._lib.vd5_destroy(self._h)
            self._h = None

    # ── Reload model từ file (sau khi finetune) ──────────────────────────────
    def reload(self, model_path: str | None = None) -> bool:
        """Nạp lại trọng số từ file (vẫn dùng handle cũ, không tạo handle mới).
        Trả True nếu thành công. Dùng sau finetune."""
        if model_path is None:
            model_path = self.model_path
        new_h = self._lib.vd5_create(model_path.encode())
        if not new_h:
            return False
        # Giải phóng handle cũ, dùng handle mới
        self._lib.vd5_destroy(self._h)
        self._h = new_h
        self.model_path = model_path
        # Cập nhật hidden (có thể thay đổi nếu reload model khác hidden)
        hid = ctypes.c_int(0)
        self._lib.vd5_config(new_h, ctypes.byref(hid), None, None)
        self.hidden = hid.value
        return True

    # ── Mã hoá state → list[float] (dùng cho transition logging) ────────────
    def encode(self, board_bytes: bytes, head_bytes: bytes) -> list[float]:
        """
        Trả về state vector 15 chiều cho 1 rắn.
        board_bytes: int8_t[BOARD*BOARD] từ build_board_bytes()
        head_bytes:  int8_t[6] từ build_head_bytes()
        """
        ctypes.memmove(self._board_buf, board_bytes, len(board_bytes))
        ctypes.memmove(self._heads_buf, head_bytes, 6)

        # out_states: 1 snake × 15 float = 60 bytes
        ctypes.memset(self._states_buf, 0, STATE_DIM * 4)
        rc = self._lib.vd5_encode(
            self._h,
            self._board_buf,
            1,                      # n_snakes = 1
            self._heads_buf,
            self._states_buf,
        )
        if rc != 0:
            raise VD5LibError(f"vd5_encode lỗi rc={rc}")
        return list(struct.unpack_from(f'{STATE_DIM}f', self._states_buf.raw))

    # ── Suy luận action cho 1 rắn ───────────────────────────────────────────
    def step(self, board_bytes: bytes, head_bytes: bytes) -> int:
        """
        Trả về action index (0=U,1=D,2=L,3=R) cho 1 rắn.
        Dùng khi mỗi agent có model riêng.
        """
        ctypes.memmove(self._board_buf, board_bytes, len(board_bytes))
        ctypes.memmove(self._heads_buf, head_bytes, 6)
        ctypes.memset(self._actions_buf, 0xFF, 1)  # -1 = 0xFF

        rc = self._lib.vd5_step_all(
            self._h,
            self._board_buf,
            1,
            self._heads_buf,
            self._actions_buf,
        )
        if rc != 0:
            raise VD5LibError(f"vd5_step_all lỗi rc={rc}")
        v = self._actions_buf[0]
        # ctypes char_buf[i] trả bytes(1) trong Python 3
        v = v[0] if isinstance(v, (bytes, bytearray)) else v
        return v if v != 0xFF else -1

    # ── Suy luận action cho nhiều rắn dùng chung 1 model ───────────────────
    def step_all(self, board_bytes: bytes, n_snakes: int, heads_bytes: bytes) -> list[int]:
        """
        Trả về list[int] action index cho n_snakes rắn trong 1 lần gọi.
        Dùng khi nhiều rắn cùng model (self-play, league).
        board_bytes:  int8_t[BOARD*BOARD]
        heads_bytes:  int8_t[n_snakes*6]
        """
        if n_snakes <= 0 or n_snakes > self.max_n_snakes:
            raise VD5LibError(f"n_snakes={n_snakes} ngoài phạm vi [1,{self.max_n_snakes}]")

        ctypes.memmove(self._board_buf,   board_bytes,  len(board_bytes))
        ctypes.memmove(self._heads_buf,   heads_bytes,  n_snakes * 6)
        ctypes.memset( self._actions_buf, 0xFF,         n_snakes)

        rc = self._lib.vd5_step_all(
            self._h,
            self._board_buf,
            n_snakes,
            self._heads_buf,
            self._actions_buf,
        )
        if rc != 0:
            raise VD5LibError(f"vd5_step_all lỗi rc={rc}")

        result = []
        for i in range(n_snakes):
            v = self._actions_buf[i]
            v = v[0] if isinstance(v, (bytes, bytearray)) else v
            result.append(v if v != 0xFF else -1)
        return result


# ─────────────────────────────────────────────────────────────────────────────
# §4 — SELF-TEST (chạy: python3 dqn_agent.py --model models/agent_a.bin)
# ─────────────────────────────────────────────────────────────────────────────
def _self_test(model_path: str, board: int = 20) -> None:
    import time

    print("=" * 60)
    print("SELF-TEST dqn_agent.py (ctypes, không subprocess)")
    print("=" * 60)

    # 1. Nạp lib + kiểm tra schema hash
    print("[1] Nạp libvd5.so + kiểm tra schema hash...")
    h = VD5Handle(model_path)
    print(f"    OK — hidden={h.hidden}, board={h.board}, max_n={h.max_n_snakes}")

    # 2. Xây board đơn giản
    snake = [(10, 10), (10, 9), (10, 8)]
    foods = [(5, 5), (15, 15)]
    all_snakes = [snake, [(1, 1), (1, 2)]]  # 1 rắn thêm
    board_b = build_board_bytes(all_snakes, foods, board)
    head_b  = build_head_bytes(snake)
    print(f"[2] Board bytes: {len(board_b)} bytes, head bytes: {head_b.hex()}")

    # 3. Encode state
    state = h.encode(board_b, head_b)
    print(f"[3] State 15 chiều: {[f'{v:.3f}' for v in state]}")
    assert len(state) == STATE_DIM, f"Sai số chiều: {len(state)}"

    # 4. Step (1 rắn)
    a_idx = h.step(board_b, head_b)
    print(f"[4] Action index={a_idx} → char={ACTION_IDX_TO_CHAR.get(a_idx,'?')}")
    assert a_idx in (0, 1, 2, 3), f"Action không hợp lệ: {a_idx}"

    # 5. Latency (1000 lần)
    t0 = time.perf_counter()
    for _ in range(1000):
        h.step(board_b, head_b)
    dt = (time.perf_counter() - t0) * 1000
    print(f"[5] 1000 lần step: {dt:.2f}ms tổng → {dt/1000:.4f}ms/lần")

    # 6. step_all 6 rắn
    snakes6 = [snake] + [[(i, 5)] for i in range(5)]
    board6  = build_board_bytes(snakes6, foods, board)
    heads6  = build_heads_bytes(snakes6, 6)
    actions6 = h.step_all(board6, 6, heads6)
    print(f"[6] step_all 6 rắn: {[ACTION_IDX_TO_CHAR.get(a,'?') for a in actions6]}")

    t0 = time.perf_counter()
    for _ in range(1000):
        h.step_all(board6, 6, heads6)
    dt = (time.perf_counter() - t0) * 1000
    print(f"[7] 1000 × step_all(6): {dt:.2f}ms → {dt/1000:.4f}ms/lượt")

    print()
    print("✓ TẤT CẢ PASS — libvd5.so hoạt động đúng qua ctypes.")
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/agent_a.bin")
    parser.add_argument("--so",    default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    _self_test(args.model)
