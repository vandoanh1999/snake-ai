# Deploy to Battlesnake Arena

## 1. Deploy on Railway (recommended — free, auto-deploy from GitHub)

**3 minutes to public URL:**

1. Go to [railway.app](https://railway.app) → New Project → Deploy from GitHub repo
2. Select `vandoanh1999/snake-ai` → set **Root Directory** = `snake_ai`
3. Railway auto-detects `railway.toml` and deploys
4. Copy the public URL (e.g. `https://snake-ai-xxx.up.railway.app`)

No config needed — `railway.toml` handles everything.

---

## 2. Deploy on Render (also free)

1. Go to [render.com](https://render.com) → New Web Service → Connect GitHub
2. Select `vandoanh1999/snake-ai`
3. Set:
   - **Root Directory**: `snake_ai`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `python src/battlesnake_server.py --port $PORT`
4. Click Create → wait ~2 minutes for deploy

---

## 3. Register on Battlesnake Arena

1. Go to [play.battlesnake.com](https://play.battlesnake.com) → Sign in
2. **My Snakes** → Create Snake
3. Set:
   - **Name**: `snake-evo` (or any name)
   - **URL**: your Railway/Render URL (e.g. `https://snake-ai-xxx.up.railway.app`)
4. Click **Test Snake** — should show green ✓ for all endpoints
5. Enter **Global Arena** → snake joins 24/7 ladder automatically

---

## 4. Verify endpoints

```bash
curl https://your-url.railway.app/
# → {"apiversion":"1","author":"vandoanh1999","color":"#FF6B00",...}

curl -X POST https://your-url.railway.app/move \
  -H "Content-Type: application/json" \
  -d '{"game":{},"turn":0,"board":{"height":11,"width":11,"food":[],"hazards":[],"snakes":[]},"you":{"id":"1","name":"test","health":100,"body":[{"x":5,"y":5},{"x":5,"y":4},{"x":5,"y":3}],"latency":"0","head":{"x":5,"y":5},"length":3,"shout":"","squad":"","customizations":{}}}'
# → {"move":"up","shout":"..."}
```

---

## 5. Local test before deploy

```bash
python src/battlesnake_server.py --port 8000
# models/best.evo auto-downloaded from GitHub Release on first run
```

---

## Architecture note

The server uses pure-Python forward pass (~5ms per move). No C++ required at runtime.
Model auto-downloaded from GitHub Release v1.0.0 on first startup.
Heuristic flood-fill fallback if model unavailable.
