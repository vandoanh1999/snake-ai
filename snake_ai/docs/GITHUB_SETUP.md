# Hướng dẫn tạo GitHub repo riêng cho snake_ai

## Tại sao cần repo riêng?

Hiện tại snake_ai nằm trong repo `on-device-butterfly-llm` — tên không phù hợp để chia sẻ portfolio.
Nhà tuyển dụng sẽ tìm kiếm repo `snake-ai` hoặc `dqn-snake` trực tiếp.

## Các bước (chạy trong Termux)

### Bước 1: Tạo repo mới trên GitHub
Vào https://github.com/new
- Repository name: `snake-ai`  (hoặc `dqn-snake-from-scratch`)
- Description: `Deep Q-Network from scratch in C++, running on Android ARM64`
- Public ✓
- Không tích README (mình đã có rồi)

### Bước 2: Copy code vào thư mục mới và push

```bash
# Tạo thư mục riêng cho repo snake-ai
cd ~/d
cp -r b/snake_ai snake_ai_repo
cd snake_ai_repo

# Init git mới
git init
git add README.md battlesnake_arena.py tournament_evolution.py \
        league_runner.py portfolio_summary.py dqn_agent.py \
        vd5_dqn.cpp vd5_capi_clean.cpp data/tournament_results.json

# Không add file nhị phân (libvd5.so, vd5_dqn binary, model *.bin)
# Thêm .gitignore
cat > .gitignore << 'EOF'
*.bin
*.so
vd5_dqn
__pycache__/
*.pyc
league_tmp_challenger.bin
EOF

git add .gitignore
git commit -m "Initial: Snake AI DQN from scratch, C++, ARM64"

# Kết nối với GitHub (thay YOUR_USERNAME)
git remote add origin git@github.com:vandoanh1999/snake-ai.git
git branch -M main
git push -u origin main
```

### Bước 3: Thêm vào hồ sơ GitHub

Vào Settings của repo → thêm Topics:
```
reinforcement-learning  deep-q-network  c-plus-plus  android  arm64
multi-agent  snake-game  on-device-ml  battlesnake  mobile-ai
```

### Bước 4: Pin repo lên GitHub profile

Vào https://github.com/vandoanh1999 → Customize profile → Pin `snake-ai`.

---

## Sau khi push: kiểm tra README render đúng chưa

Vào `github.com/vandoanh1999/snake-ai` và kiểm tra:
- [ ] Bảng kết quả hiện rõ ràng
- [ ] ASCII diagram của architecture không bị vỡ
- [ ] Code blocks có syntax highlight

Nếu cần sửa thêm, chỉ cần chỉnh README.md rồi `git push`.
