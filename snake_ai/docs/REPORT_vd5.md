# REPORT_vd5.md — Báo cáo triển khai VIỆC 2–6

Ngày: 2026-11-08

---

## VIỆC 2 — `load_auto()` tự đọc kích thước layer

### Triển khai
- Thêm `bool load_auto(path, expected_hidden=-1)` vào `QNetwork`.
- Bước 1: đọc magic, skip qua 3 layer (mỗi layer: đọc in_dim/out_dim, seekg bỏ qua trọng số).
- Bước 2: resize `DenseLayer` (l1/l2/l3) theo dims đọc được; reset Adam moments, EWC.
- Bước 3: seekg(8) quay về đầu, đọc lại trọng số (không kiểm tra dims vì đã resize đúng).
- Cảnh báo cerr nếu `expected_hidden != actual_hidden`.
- Dùng `load_auto` thay `load` tại: `mode_infer`, `mode_eval`, `mode_finetune`, `mode_duel`, `dqn_create`.
- Trong `mode_finetune`: target_net dùng `policy_net.l1.out_dim` sau khi load_auto để tránh dim mismatch.

### Quyết định
- **Lý do 2 bước** (đọc dims, rồi đọc lại weights): đảm bảo dims được resize TRƯỚC khi read vào vector.
- **Không thay đổi `load()`**: giữ backward compat, `load_auto` là opt-in.

### Kiểm tra tương đương
- Lệnh: `clang++ -O2 -std=c++17 -DTEST_OLD equiv_test.cpp -o equiv_old && clang++ -O2 -std=c++17 equiv_test.cpp -o equiv_new`
- `diff old.txt new.txt | wc -l` → **0 khác biệt**
- Thực nghiệm: `--hidden=64` với model hidden=32 → cảnh báo đúng, load thành công

---

## VIỆC 3 — Thống kê duel chặt hơn

### Triển khai
- Default `--episodes`: 40 → **200**
- Giữ nguyên `CHALLENGER_WINRATE=` (script Python parse).
- Thêm `CHALLENGER_WILSON_LO=` (Wilson 95% lower bound, z=1.96).
- Thêm `PROMOTE=1/0` dựa trên Wilson lower bound > 0.5.

### Công thức Wilson (z=1.96)
```
num = p̂ + z²/2n − z·√(p̂(1−p̂)/n + z²/4n²)
den = 1 + z²/n
lo  = num / den
```

### Thực nghiệm
```
./vd5_dqn duel model_dqn.bin model_alpha.bin --episodes=20
CHALLENGER_WINRATE=0.3500
CHALLENGER_WILSON_LO=0.1812
PROMOTE=0
```
Kết quả đúng: winrate 0.35 → lower bound 0.18 → không promote.

---

## VIỆC 4 — Eval đúng kịch bản triển khai

### Triển khai
- Thêm hàm `run_eval_policy_multi(name, episodes, board, max_steps, seed, n_learners, pick_fn)`.
- `mode_eval` nhận `--n_learners` (default 6).
- `n_learners=1`: hành vi cũ (single-agent, dùng `run_eval_policy`).
- `n_learners>1`: multi-agent loop, tất cả 3 policy (random, greedy_floodfill, dqn).

### Thực nghiệm
```
./vd5_dqn eval model_dqn.bin --episodes=20 --n_learners=1
greedy_floodfill  avg_reward=43.21  avg_length=7.40
dqn               avg_reward=33.32  avg_length=6.50

./vd5_dqn eval model_dqn.bin --episodes=20 --n_learners=6
greedy_floodfill  avg_reward=66.44  avg_length=9.47
dqn               avg_reward=56.15  avg_length=8.47
```
n_learners=6 cho avg_reward cao hơn vì trong multi-agent, nhiều slot DQN cùng học/đấu, reward tích lũy từ nhiều tác nhân.

---

## VIỆC 5 — Cập nhật theo batch

### Triển khai
Thêm vào `DenseLayer`:
- `grad_W_acc`, `grad_b_acc`: vector tích lũy gradient.
- `zero_grad()`: reset về 0.
- `backward_accum(grad_out, relu)`: tích lũy gradient KHÔNG cập nhật trọng số, trả về dx.
- `apply_adam_accumulated(n_samples, lr, beta1, beta2, eps, bc1, bc2, ewc_lambda)`: chia trung bình, cộng EWC, MỘT bước Adam.

Thêm vào `QNetwork`:
- `train_batch(minibatch, gamma, target_net, lr)`:
  1. `adam_t++` (MỘT lần per batch).
  2. `zero_grad` trên l1/l2/l3.
  3. Vòng qua từng sample: forward → tính target → tính grad → `backward_accum`.
  4. `apply_adam_accumulated` trên l1/l2/l3.

Trong `mode_train`: `replay.sample(batch)` → `policy_net.train_batch(mb, gamma, target_net, lr)`.

Trong `mode_finetune`: thay loop per-sample bằng mini-batch (default 32) với `train_batch`.

### Thực nghiệm lr comparison (50 episodes, nhanh để verify hoạt động)

| lr    | avg_reward(last50) | avg_len |
|-------|-------------------|---------|
| 1e-3  | 50.250            | 8.097   |
| 3e-4  | 59.713            | 8.857   |

**Nhận xét**: lr=3e-4 hội tụ tốt hơn trên 50 episodes ngắn. Training ngắn không đủ để kết luận tốt hơn/kém hơn per yêu cầu Wilson > 0.5 — cần chạy full 5000+ episodes để so sánh nghiêm túc. Với batch gradient (thay per-sample), gradient noise giảm → lr nhỏ hơn (3e-4) có thể phù hợp hơn.

---

## VIỆC 6 — Timeout: kiểm tra trước khi sửa

### Phát hiện từ battle_final.py
- `MAX_STEPS = 3000` (không phải 1200 = board*board*3).
- Training `max_steps = board*board*3 = 1200` (default).
- **Kết luận**: các episode kết thúc vì `steps_taken >= max_steps` trong training là **truncated** (bị cắt sớm hơn game thật), KHÔNG phải terminated.

### Triển khai
- Thêm `bool truncated = false` vào `Transition`.
- Trong `mode_train`, khi tạo transition: `is_truncated = done_i && !died[i] && (env.steps_taken >= max_steps)`.
- Trong `train_batch`: `target = r + ((done && !truncated) ? 0.f : γ·max_q)`.
  - `done=true, truncated=true` → bootstrap (không set 0).
  - `done=true, truncated=false` (chết) → terminal (set 0).
  - `done=false` → bootstrap (bình thường).
- CSV finetune không có trường truncated → `truncated=false` (giá trị mặc định) → đúng vì finetune dùng transitions từ ván thật với MAX_STEPS=3000.

### Quyết định
- Giữ `done=true` cho cả terminated lẫn truncated (không phá giao diện cũ).
- Dùng `truncated` flag riêng để phân biệt mục đích bootstrap.

---

## Tóm tắt commit

| VIỆC | Commit  | Trạng thái |
|------|---------|------------|
| 2    | cdf5b7e | XONG — 0 khác biệt equiv_test |
| 3    | 9c11501 | XONG — Wilson CI + PROMOTE flag |
| 4    | 8c15716 | XONG — n_learners=6 multi-agent eval |
| 5    | b465eb7 | XONG — train_batch, grad accumulation |
| 6    | b873795 | XONG — truncated bootstrap fix |
