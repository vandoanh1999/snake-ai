# Yêu cầu sửa vd5_dqn.cpp

## Quy tắc chung (áp dụng cho mọi VIỆC)

- Commit git trạng thái hiện tại **trước** khi sửa. Giữ bản cũ thành `vd5_dqn_old.cpp` để so sánh.
- Mọi thay đổi `QNetwork` / `SnakeEnv` phải áp dụng đồng thời cho cả `vd5_dqn.cpp` **và** `vd5_capi_clean.cpp`.
- **Không** thay đổi định dạng state 15 chiều hay thứ tự đặc trưng — `dqn_agent.py` phải khớp bit-for-bit.
- **Không** thay đổi dòng `CHALLENGER_WINRATE=<giá trị>` (script Python parse dòng này).
- Sau mỗi VIỆC 3–6: huấn luyện bản mới vs bản cũ cùng seed cùng thời gian, đấu 200 ván, ghi
  winrate + Wilson lower bound + eval `--n_learners=6` vào `REPORT_vd5.md`.
  Chỉ kết luận "tốt hơn" khi **Wilson lower bound > 0.5**.

---

## VIỆC 1 — Lưới chiếm chỗ *(chỉ tăng tốc, kết quả phải GIỐNG HỆT)*

- Thêm `uint8_t occ[400]` vào `SnakeEnv` đếm số đốt thân của **mọi rắn** ở mỗi ô (không phải mã số
  rắn, vì đầu và đuôi cùng một rắn có thể trùng ô khi ăn).
- Dựng lại `occ` ở **CUỐI** `step_all()` và trong `reset()`. Không dựng ở đầu `step_all`.
- `blocked_for(agent, p)`: bị chặn khi `occ[p] − (p == đuôi của agent ? 1 : 0) > 0`.
- `flood_fill_for`: thay tìm tuyến tính bằng `bool visited[400]`. Giữ nguyên thứ tự duyệt và `cap=40`.
- **Kiểm tra tương đương (bắt buộc):** chạy bản cũ và bản mới với cùng hạt giống trên 100.000 bước
  ngẫu nhiên. So từng bước: 15 đặc trưng trạng thái, `safe_actions`, kết quả `flood_fill`, phần thưởng.
  Phải **giống hệt**. In tốc độ trước/sau (bước/giây, trung vị 5 lần).

**VIỆC 1: XONG — 100.000 bước 0 khác biệt, 3.560→87.524 bước/giây**

---

## VIỆC 2 — `load()` tự đọc kích thước layer

- Thêm `QNetwork::load_auto(path)`: đọc `in_dim`/`out_dim` của từng layer từ file trước, dựng mạng
  đúng kích thước, **sau đó** nạp trọng số.
- Dùng `load_auto` trong: `infer`, `eval`, `finetune`, `duel`, C-API (`dqn_create`).
- Nếu `--hidden` truyền vào không khớp kích thước trong file: **cảnh báo** và dùng kích thước trong file.

---

## VIỆC 3 — Thống kê duel chặt hơn

- Đổi mặc định `--episodes=200` (cũ: 40).
- Giữ **nguyên** dòng `CHALLENGER_WINRATE=<giá trị>`.
- Thêm dòng `CHALLENGER_WILSON_LO=<Wilson 95% lower bound>`.
- Thêm dòng `PROMOTE=1` nếu Wilson lower bound > 0.5, ngược lại `PROMOTE=0`.
- Công thức Wilson score (95%, z=1.96):

  ```
  (p̂ + z²/2n − z·√(p̂(1−p̂)/n + z²/4n²)) / (1 + z²/n)
  ```

---

## VIỆC 4 — Eval đúng kịch bản triển khai

- Thêm `--n_learners` vào `eval` (mặc định 6).
- Khi `--n_learners > 1`: vòng đa tác nhân cho cả 3 policy (random, greedy_floodfill, dqn) với cùng N.
- Giữ chế độ cũ khi `--n_learners=1`.

---

## VIỆC 5 — Cập nhật theo batch

- Thêm `train_batch(minibatch)`: cộng dồn gradient qua **tất cả** mẫu, chia cho batch size, cộng
  EWC penalty **một lần**, rồi thực hiện **một** bước Adam (`adam_t` tăng 1 mỗi batch).
- Dùng cho cả `mode_train` lẫn `mode_finetune`.
- Sau khi xong: thử `lr ∈ {1e-3, 3e-4}`, báo cáo cả hai.

---

## VIỆC 6 — Timeout: kiểm tra trước khi sửa

- Mở `battle_final.py`, tìm độ dài game thực tế và cách dùng `REWARD_SURVIVE`.
- Nếu `max_steps` khớp → kết thúc thật → giữ `done=True`.
- Nếu bị cắt sớm trong huấn luyện → tách `terminated`/`truncated`; dùng bootstrap:
  `target = r + γ·max Q(s2)` cho bước bị truncated (không cộng terminal = 0).
