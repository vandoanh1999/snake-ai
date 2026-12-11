CXX      = clang++
CXXFLAGS = -O3 -std=c++17 -march=armv8.4-a
SRC      = snake_evo.cpp
BIN      = snake_evo

.PHONY: build test train-quick clean smoke

build: $(BIN)

$(BIN): $(SRC)
	$(CXX) $(CXXFLAGS) $< -o $@

test: build
	python3 -m pytest tests/ -v --tb=short

train-quick: build
	mkdir -p models/quick
	./$(BIN) evo_train --pop=4 --episodes=2000 --eval_every=1000 \
	    --log_every=500 --pbt_every=500 --out_dir=models/quick

clean:
	rm -f $(BIN) models/quick/*.evo

smoke: build
	./$(BIN) evo_train --pop=2 --episodes=100 --eval_every=50 \
	    --log_every=50 --pbt_every=50 --out_dir=/tmp/smoke_test
