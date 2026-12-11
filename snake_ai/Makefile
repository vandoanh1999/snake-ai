CXX      ?= clang++
CXXFLAGS  = -O3 -std=c++17 -march=armv8.4-a
SRC       = src/snake_evo.cpp
BIN       = snake_evo
MODEL_URL = https://github.com/vandoanh1999/snake-ai/releases/latest/download/best.evo
MODEL_OUT = models/best.evo

.PHONY: build test train-smoke demo arena setup clean smoke

## build: compile snake_evo from src/snake_evo.cpp
build: $(BIN)

$(BIN): $(SRC)
	$(CXX) $(CXXFLAGS) -o $@ $<

## setup: install Python dependencies
setup:
	pip install -r requirements.txt

## test: build then run all pytest tests
test: build
	python3 -m pytest tests/ -v --tb=short

## train-smoke: quick 10k episode run to verify pipeline
train-smoke: build
	mkdir -p models/smoke
	./$(BIN) evo_train \
	  --pop=4 --episodes=10000 --traj_len=128 \
	  --eval_every=2000 --eval_eps=20 \
	  --out_dir=models/smoke --seed=42

## demo: download pretrained model and benchmark vs greedy
demo: build
	@mkdir -p models
	@if [ ! -f $(MODEL_OUT) ]; then \
	  echo "Downloading pretrained model..."; \
	  curl -fsSL $(MODEL_URL) -o $(MODEL_OUT) || \
	  (echo "Download failed. Run: make train-smoke" && exit 1); \
	fi
	./$(BIN) evo_benchmark $(MODEL_OUT) --episodes=100

## smoke: minimal 200-episode sanity check (for CI)
smoke: build
	mkdir -p models/ci_smoke
	./$(BIN) evo_train --pop=2 --episodes=200 --eval_every=100 \
	    --log_every=100 --pbt_every=100 --out_dir=models/ci_smoke

## clean: remove compiled binary and ephemeral models
clean:
	rm -f $(BIN)
	rm -rf models/smoke models/ci_smoke
