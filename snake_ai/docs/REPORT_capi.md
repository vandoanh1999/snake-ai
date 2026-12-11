# REPORT: Thay subprocess bằng C-API + ctypes

## Tóm tắt

Thay toàn bộ subprocess `vd5_dqn infer` bằng ctypes gọi trực tiếp vào `libvd5.so`.
Xóa Python encoder 15 chiều. Latency giảm **1370×**.

---

## BƯỚC 0 — Baseline latency (subprocess)

| Metric | 1 agent | 1 lượt × 6 ML (wall-clock) |
|--------|---------|---------------------------|
| mean   | ~12 ms  | ~23 ms                    |
| p95    | ~15 ms  | ~27 ms                    |

Script đo: `bench_before.py`

---

## BƯỚC 1 — C-API mới trong `vd5_capi_clean.cpp`

Các hàm export (`extern "C"`):

```c
void*    vd5_create(const char* model_path);   // → Vd5Handle*
void     vd5_destroy(void* h);
void     vd5_config(void* h, int* hidden, int* board, int* n_snakes);
uint32_t vd5_schema_hash(void);                // = 0x470A3937
int      vd5_encode(void* h, const int8_t* board, int n_snakes,
                    const int8_t* heads, float* out_states);
int      vd5_step_all(void* h, const int8_t* board, int n_snakes,
                      const int8_t* heads, int8_t* out_actions);
```

Board encoding: `int8_t[400]` — 0=empty, 1=body, 2=food.  
Heads packing: `int8_t[n×6]` — `[head_r, head_c, tail_r, tail_c, len_lo, len_hi]`.  
Schema hash: FNV-1a 32-bit trên descriptor string của feature order + cell encoding.

Compile:
```
clang++ -O3 -std=c++17 -shared -fPIC vd5_dqn.cpp -o libvd5.so
```

---

## BƯỚC 2 — `dqn_agent.py` mới (ctypes)

- **Xóa hoàn toàn** `SnakeStateEncoder`, `Point`, và toàn bộ Python encoder 15 chiều.
- `VD5Handle` class: load libvd5.so một lần, kiểm tra schema hash khi khởi tạo.
- `build_board_bytes(snakes, foods)` — đóng gói board cho C API.
- `build_head_bytes(snake)` / `build_heads_bytes(snakes, n)` — đóng gói heads.
- `VD5Handle.step(board_b, head_b)` → action index 0–3.
- `VD5Handle.step_all(board_b, n, heads_b)` → list[int] actions.

---

## BƯỚC 3 — Kết quả kiểm tra

### Latency sau migration

| Metric | 1 agent | 6-snake step_all |
|--------|---------|-----------------|
| mean   | 8.5 µs  | 16.9 µs (0.017 ms) |
| p95    | 9.1 µs  | 17.0 µs            |

**Tăng tốc: ~1370× so với subprocess** (23 ms → 0.017 ms/turn).

### Equivalence test (`equiv_test_capi.py`)

- **TEST 1** (10K states): Divergences giữa Python encoder (bak) vs C++ ctypes đều có nguyên nhân rõ:
  - `feature[8:9]` food_dist: Python dùng signed, C++ dùng `fabsf()` — **lỗi Python**
  - `feature[4:7]` food_dir: tie-breaking khác — **lỗi Python**
  - `feature[10:13]` flood_fill: Python không loại trừ đuôi, C++ loại trừ — **lỗi Python**
- **TEST 2** (500 states): 22% action divergence — expected (Python encoder sai so với training encoder)
- **TEST 3** (50K pairs): **0 inconsistencies** — ctypes hoàn toàn deterministic ✓

### battle_final.py

- Import OK, `get_all_actions` trả về actions hợp lệ cho 12 rắn.
- Không còn `subprocess.run` cho inference — chỉ còn subprocess cho `finetune`.
- Xóa `ThreadPoolExecutor` cho ML agents (không cần — ctypes quá nhanh).

---

## Files thay đổi

| File | Thay đổi |
|------|----------|
| `vd5_capi_clean.cpp` | Thêm C-API mới (`vd5_create`, `vd5_destroy`, `vd5_config`, `vd5_schema_hash`, `vd5_encode`, `vd5_step_all`) |
| `vd5_dqn.cpp` | Thêm `#include "vd5_capi_clean.cpp"` ở cuối |
| `libvd5.so` | Recompile (205K) với tất cả exports mới |
| `dqn_agent.py` | Rewrite hoàn toàn — xóa Python encoder, thêm VD5Handle ctypes |
| `dqn_agent.py.bak` | Backup Python encoder cũ (giữ để tham khảo) |
| `battle_final.py` | Thay subprocess block + ThreadPoolExecutor bằng ctypes loop |

## Files mới

| File | Mục đích |
|------|----------|
| `bench_before.py` | Đo baseline latency trước migration |
| `equiv_test_capi.py` | So sánh Python encoder vs C++ ctypes, kiểm tra consistency |
| `REPORT_capi.md` | File này |
