# Encoder Drift Fix

## Before

| File | STATE_DIM | Note |
|------|-----------|------|
| vd5_dqn.cpp | 15 | Legacy DQN — intentionally different |
| battlesnake_server.py (old) | 15 | BUG: server used old DQN encoder |
| battlesnake_arena.py (old) | 27 | BUG: arena used mid-transition encoder |
| snake_evo.cpp | 48 | Source of truth |

**Risk:** 3 different encoders → inference produces garbage without error.

## After

| File | STATE_DIM | Role |
|------|-----------|------|
| src/snake_evo.cpp | 48 | C++ training source of truth |
| src/battlesnake_server.py | 48 | Rewritten — `encode_state_48()` matches C++ exactly |
| src/battlesnake_arena.py | 48 | Upgraded — same function |
| vd5_dqn.cpp | 15 | Legacy, clearly labeled, not used by evo pipeline |

## Locking mechanism

`tests/test_encoding.py` — 24 assertions covering:
- Output shape (always 48)
- Determinism (same input → same output)
- Wall danger flags
- Food direction and distance
- Health dimension
- Flood-fill space
- Enemy proximity flags
- Game progress
- Edge cases (no enemies, no food)

**CI fails if any test breaks** → encoder changes must pass tests.

## Single encoder rule

Python code in `src/` imports `encode_state_48` from `battlesnake_server.py`.
If the C++ state space changes:
1. Update `src/snake_evo.cpp` `encode_state_for()`
2. Update `src/battlesnake_server.py` `encode_state_48()`
3. Run `pytest tests/test_encoding.py` — tests must pass
4. Update STATE_DIM constant in both files

No separate encoder tool is needed: the test suite IS the contract.
