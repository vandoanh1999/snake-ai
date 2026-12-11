#!/bin/bash
# Download pretrained snake_evo model from GitHub Releases
set -euo pipefail

REPO="vandoanh1999/snake-ai"
OUT="${1:-models/best.evo}"

mkdir -p "$(dirname "$OUT")"

echo "Downloading pretrained model to $OUT ..."
curl -fsSL \
  "https://github.com/${REPO}/releases/latest/download/best.evo" \
  -o "$OUT"

SIZE=$(wc -c < "$OUT")
echo "Done. $(( SIZE / 1024 )) KB saved to $OUT"
echo ""
echo "Run benchmark: ./snake_evo evo_benchmark $OUT --episodes=100"
