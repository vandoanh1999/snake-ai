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

**VIỆC 2: XONG — equiv_test 0 khác biệt. Commit cdf5b7e.**

- Thêm `QNetwork::load_auto(path)`: đọc `in_dim`/`out_dim` của từng layer từ file trước, dựng mạng
  đúng kích thước, **sau đó** nạp trọng số.
- Dùng `load_auto` trong: `infer`, `eval`, `finetune`, `duel`, C-API (`dqn_create`).
- Nếu `--hidden` truyền vào không khớp kích thước trong file: **cảnh báo** và dùng kích thước trong file.
- mode_finetune: `target_net` dùng `policy_net.l1.out_dim` thay vì `hidden` CLI.

---

## VIỆC 3 — Thống kê duel chặt hơn

**VIỆC 3: XONG — Commit 9c11501.**

- Đổi mặc định `--episodes=200` (cũ: 40).
- Giữ **nguyên** dòng `CHALLENGER_WINRATE=<giá trị>`.
- Thêm dòng `CHALLENGER_WILSON_LO=<Wilson 95% lower bound>`.
- Thêm dòng `PROMOTE=1` nếu Wilson lower bound > 0.5, ngược lại `PROMOTE=0`.

---

## VIỆC 4 — Eval đúng kịch bản triển khai

**VIỆC 4: XONG — Commit 8c15716.**

- Thêm hàm `run_eval_policy_multi` trước `mode_eval`.
- Thêm `--n_learners` vào `eval` (mặc định 6).
- Khi `--n_learners > 1`: dùng `run_eval_policy_multi` cho cả 3 policy.
- Giữ chế độ cũ khi `--n_learners=1`.

---

## VIỆC 5 — Cập nhật theo batch

**VIỆC 5: XONG — Commit b465eb7.**

- Thêm `zero_grad/backward_accum/apply_adam_accumulated` vào `DenseLayer`.
- Thêm `train_batch(minibatch, gamma, target_net, lr)` vào `QNetwork` (định nghĩa ngoài lớp).
- Thêm `bool truncated = false` vào `Transition`.
- `mode_train`: thay loop `train_step` × batch_size → 1 lần `train_batch`.
- `mode_finetune`: thay loop per-sample → loop mini-batch với `--batch=32`.

---

## VIỆC 6 — Timeout: bootstrap cho truncated transitions

**VIỆC 6: XONG — Commit b873795.**

- Training `max_steps=1200` < battle `MAX_STEPS=3000` → episode kết thúc vì timeout là truncated.
- `is_truncated = done_i && !died[i] && steps_taken >= max_steps`.
- `train_batch`: target = `r + γ·max_q` khi truncated (bootstrap thay vì 0).
- CSV finetune: không có trường truncated → default `false` (OK).
