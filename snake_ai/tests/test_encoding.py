#!/usr/bin/env python3
"""
Tests for encode_state_48() in battlesnake_server.py.
Run: python3 -m pytest tests/test_encoding.py -v --tb=short
"""
import sys
import os

# Add src/ to path (battlesnake_server lives there after restructure)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from battlesnake_server import encode_state_48, STATE_DIM, flood_fill


def make_empty_board(H=11, W=11):
    return [[0] * W for _ in range(H)]


class TestOutputShape:
    def test_output_length_is_48(self):
        board = make_empty_board()
        s = encode_state_48(board, 11, 11, 5, 5, 4, 5, 3)
        assert len(s) == STATE_DIM == 48, f"Expected 48 dims, got {len(s)}"

    def test_output_length_with_enemies(self):
        board = make_empty_board()
        enemies = [(2, 3, 5), (8, 7, 4), (1, 1, 3)]
        s = encode_state_48(board, 11, 11, 5, 5, 4, 5, 3, enemy_heads=enemies)
        assert len(s) == 48

    def test_all_values_are_finite(self):
        board = make_empty_board()
        s = encode_state_48(board, 11, 11, 5, 5, 4, 5, 3)
        for i, v in enumerate(s):
            assert v == v and abs(v) < 1e9, f"dim {i} = {v} is not finite"


class TestDeterminism:
    def test_same_input_same_output(self):
        board = make_empty_board()
        board[3][4] = 2  # food
        board[7][7] = 1  # body
        args = (board, 11, 11, 5, 5, 4, 5, 3)
        s1 = encode_state_48(*args)
        s2 = encode_state_48(*args)
        assert s1 == s2, "encode_state_48 is not deterministic"

    def test_deterministic_with_enemies(self):
        board = make_empty_board()
        board[2][3] = 2
        enemies = [(1, 1, 4), (9, 9, 3)]
        s1 = encode_state_48(board, 11, 11, 5, 5, 4, 5, 3, enemy_heads=enemies, turn=10)
        s2 = encode_state_48(board, 11, 11, 5, 5, 4, 5, 3, enemy_heads=enemies, turn=10)
        assert s1 == s2


class TestBoundaryConditions:
    def test_empty_board_returns_valid_state(self):
        """Empty board (no food, no bodies) phải return valid state."""
        board = make_empty_board()
        s = encode_state_48(board, 11, 11, 5, 5, 4, 5, 3)
        assert len(s) == 48
        # Không có danger trong empty board với head ở giữa
        assert s[0] == 0.0  # up not blocked
        assert s[1] == 0.0  # down not blocked
        assert s[2] == 0.0  # left not blocked
        assert s[3] == 0.0  # right not blocked

    def test_wall_at_edge_up_is_danger(self):
        """Head ở row 0 → up là tường → s[0] = 1.0."""
        board = make_empty_board()
        s = encode_state_48(board, 11, 11, 0, 5, -1, -1, 3)
        assert s[0] == 1.0, f"Expected danger up=1.0, got {s[0]}"

    def test_wall_at_edge_left_is_danger(self):
        """Head ở col 0 → left là tường → s[2] = 1.0."""
        board = make_empty_board()
        s = encode_state_48(board, 11, 11, 5, 0, 4, 0, 3)
        assert s[2] == 1.0, f"Expected danger left=1.0, got {s[2]}"

    def test_no_enemies_state(self):
        """Không có enemy → dims 15-19 phải có dist=1.0."""
        board = make_empty_board()
        s = encode_state_48(board, 11, 11, 5, 5, 4, 5, 3, enemy_heads=[])
        assert s[17] == 1.0, f"Expected no-enemy dist=1.0, got {s[17]}"

    def test_single_cell_board(self):
        """Board 1×1 — không có lối thoát."""
        board = [[0]]
        s = encode_state_48(board, 1, 1, 0, 0, -1, -1, 1)
        assert len(s) == 48
        # Tất cả 4 directions đều bị block (tường)
        assert s[0] == 1.0
        assert s[1] == 1.0
        assert s[2] == 1.0
        assert s[3] == 1.0


class TestFoodDirection:
    def test_food_above_sets_up_flag(self):
        """Food ở row nhỏ hơn head (phía trên) → s[4] = 1.0."""
        board = make_empty_board()
        board[2][5] = 2  # food ở row 2, head ở row 5
        s = encode_state_48(board, 11, 11, 5, 5, 4, 5, 3)
        assert s[4] == 1.0, f"food above: expected s[4]=1.0, got {s[4]}"
        assert s[5] == 0.0, f"food above: expected s[5]=0.0, got {s[5]}"

    def test_food_below_sets_down_flag(self):
        """Food ở row lớn hơn head (phía dưới) → s[5] = 1.0."""
        board = make_empty_board()
        board[8][5] = 2  # food ở row 8, head ở row 5
        s = encode_state_48(board, 11, 11, 5, 5, 4, 5, 3)
        assert s[5] == 1.0, f"food below: expected s[5]=1.0, got {s[5]}"
        assert s[4] == 0.0

    def test_food_left_sets_left_flag(self):
        """Food ở col nhỏ hơn head → s[6] = 1.0."""
        board = make_empty_board()
        board[5][2] = 2  # food ở col 2, head ở col 5
        s = encode_state_48(board, 11, 11, 5, 5, 4, 5, 3)
        assert s[6] == 1.0, f"food left: expected s[6]=1.0, got {s[6]}"

    def test_food_right_sets_right_flag(self):
        """Food ở col lớn hơn head → s[7] = 1.0."""
        board = make_empty_board()
        board[5][8] = 2  # food ở col 8, head ở col 5
        s = encode_state_48(board, 11, 11, 5, 5, 4, 5, 3)
        assert s[7] == 1.0, f"food right: expected s[7]=1.0, got {s[7]}"


class TestHealth:
    def test_health_full(self):
        """health=100 → s[26] = 1.0."""
        board = make_empty_board()
        s = encode_state_48(board, 11, 11, 5, 5, 4, 5, 3, health=100)
        assert s[26] == 1.0, f"Expected s[26]=1.0 for full health, got {s[26]}"

    def test_health_half(self):
        """health=50 → s[26] = 0.5."""
        board = make_empty_board()
        s = encode_state_48(board, 11, 11, 5, 5, 4, 5, 3, health=50)
        assert abs(s[26] - 0.5) < 1e-6, f"Expected s[26]=0.5, got {s[26]}"

    def test_health_zero(self):
        """health=0 → s[26] = 0.0."""
        board = make_empty_board()
        s = encode_state_48(board, 11, 11, 5, 5, 4, 5, 3, health=0)
        assert s[26] == 0.0, f"Expected s[26]=0.0 for zero health, got {s[26]}"


class TestFloodFill:
    def test_flood_fill_open_space(self):
        """Open board → flood fill phải bằng FF_CAP (capped)."""
        board = make_empty_board(20, 20)
        cnt = flood_fill(board, 10, 10, -1, -1, 20, 20)
        from battlesnake_server import FF_CAP
        assert cnt == FF_CAP

    def test_flood_fill_blocked_start(self):
        """Blocked start → 0."""
        board = make_empty_board()
        board[5][5] = 1
        cnt = flood_fill(board, 5, 5, -1, -1, 11, 11)
        assert cnt == 0

    def test_flood_fill_counts_accessible_cells(self):
        """Small 3×3 board, 1 cell blocked → phải đếm đúng."""
        board = [[0, 0, 0], [0, 1, 0], [0, 0, 0]]
        # start từ (0,0), tail (-1,-1), không có lối thoát qua (1,1)
        cnt = flood_fill(board, 0, 0, -1, -1, 3, 3)
        assert cnt >= 1


class TestEnemyInfo:
    def test_adjacent_enemy_flag(self):
        """Enemy head ngay cạnh → s[20] = 1.0."""
        board = make_empty_board()
        # Head ở (5,5), enemy head ở (4,5) = adjacent up
        enemies = [(4, 5, 5)]
        s = encode_state_48(board, 11, 11, 5, 5, -1, -1, 3, enemy_heads=enemies)
        assert s[20] == 1.0, f"Expected adjacent enemy flag=1.0, got {s[20]}"

    def test_no_adjacent_enemy(self):
        """Enemy head không kề → s[20] = 0.0."""
        board = make_empty_board()
        enemies = [(2, 2, 5)]
        s = encode_state_48(board, 11, 11, 5, 5, -1, -1, 3, enemy_heads=enemies)
        assert s[20] == 0.0

    def test_dangerous_move_flag(self):
        """Enemy lớn hơn ở cạnh ô up → s[21] = 1.0."""
        board = make_empty_board()
        # Head (5,5), move up → (4,5). Enemy ở (3,5) kề (4,5), len > my len
        enemies = [(3, 5, 10)]  # enemy len=10 > my len=3
        s = encode_state_48(board, 11, 11, 5, 5, -1, -1, 3, enemy_heads=enemies)
        assert s[21] == 1.0, f"Expected dangerous up move=1.0, got {s[21]}"

    def test_game_progress(self):
        """turn=250 → s[46] = 0.5."""
        board = make_empty_board()
        s = encode_state_48(board, 11, 11, 5, 5, -1, -1, 3, turn=250)
        assert abs(s[46] - 0.5) < 1e-6, f"Expected s[46]=0.5 at turn=250, got {s[46]}"
