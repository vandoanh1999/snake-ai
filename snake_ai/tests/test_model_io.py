#!/usr/bin/env python3
"""
Tests for snake_evo model I/O.
Dùng subprocess để test: evo_train → save → evo_eval → evo_export.
Run: python3 -m pytest tests/test_model_io.py -v --tb=short
"""
import sys
import os
import subprocess
import json
import tempfile
import shutil

# Add snake_ai to path
SNAKE_AI_DIR = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, SNAKE_AI_DIR)

SNAKE_EVO_BIN = os.path.join(SNAKE_AI_DIR, 'snake_evo')


def skip_if_no_binary():
    """Skip test nếu snake_evo chưa được compile."""
    import pytest
    if not os.path.exists(SNAKE_EVO_BIN):
        pytest.skip(f"snake_evo binary not found at {SNAKE_EVO_BIN}. Run: make build")


class TestSnakeEvoTrainSaveLoad:
    def test_smoke_train_creates_model(self):
        """evo_train --pop=2 --episodes=100 → tạo được file .evo."""
        skip_if_no_binary()
        with tempfile.TemporaryDirectory() as tmpdir:
            result = subprocess.run(
                [SNAKE_EVO_BIN, 'evo_train',
                 '--pop=2', '--episodes=100',
                 '--eval_every=50', '--log_every=50',
                 '--pbt_every=50',
                 f'--out_dir={tmpdir}'],
                capture_output=True, text=True, timeout=120
            )
            assert result.returncode == 0, (
                f"evo_train failed (rc={result.returncode})\n"
                f"stdout: {result.stdout[-500:]}\n"
                f"stderr: {result.stderr[-500:]}"
            )
            # Phải có ít nhất 1 file .evo trong out_dir
            evo_files = [f for f in os.listdir(tmpdir) if f.endswith('.evo')]
            assert len(evo_files) > 0, f"No .evo files found in {tmpdir}. Dir: {os.listdir(tmpdir)}"

    def test_evo_export_produces_valid_json(self):
        """evo_train → evo_export → JSON với state_dim=48."""
        skip_if_no_binary()
        with tempfile.TemporaryDirectory() as tmpdir:
            # Train
            result = subprocess.run(
                [SNAKE_EVO_BIN, 'evo_train',
                 '--pop=2', '--episodes=100',
                 '--eval_every=50', '--log_every=50',
                 '--pbt_every=50',
                 f'--out_dir={tmpdir}'],
                capture_output=True, text=True, timeout=120
            )
            assert result.returncode == 0, f"evo_train failed: {result.stderr[-300:]}"

            # Tìm file best.evo hoặc bất kỳ .evo nào
            evo_files = sorted(
                [os.path.join(tmpdir, f) for f in os.listdir(tmpdir) if f.endswith('.evo')]
            )
            assert evo_files, "No .evo files produced"
            evo_path = evo_files[0]

            # Export to JSON
            json_path = os.path.join(tmpdir, 'exported.json')
            result = subprocess.run(
                [SNAKE_EVO_BIN, 'evo_export', evo_path, f'--out={json_path}'],
                capture_output=True, text=True, timeout=30
            )
            assert result.returncode == 0, (
                f"evo_export failed (rc={result.returncode})\n"
                f"stderr: {result.stderr[-300:]}"
            )
            assert os.path.exists(json_path), "JSON export file not created"

            with open(json_path) as f:
                data = json.load(f)
            assert 'state_dim' in data, "JSON missing 'state_dim' field"
            assert data['state_dim'] == 48, (
                f"Expected state_dim=48, got {data['state_dim']}"
            )

    def test_evo_eval_no_crash(self):
        """evo_train → evo_eval → no crash."""
        skip_if_no_binary()
        with tempfile.TemporaryDirectory() as tmpdir:
            # Train
            result = subprocess.run(
                [SNAKE_EVO_BIN, 'evo_train',
                 '--pop=2', '--episodes=100',
                 '--eval_every=50', '--log_every=50',
                 '--pbt_every=50',
                 f'--out_dir={tmpdir}'],
                capture_output=True, text=True, timeout=120
            )
            assert result.returncode == 0, f"evo_train failed: {result.stderr[-300:]}"

            evo_files = sorted(
                [os.path.join(tmpdir, f) for f in os.listdir(tmpdir) if f.endswith('.evo')]
            )
            assert evo_files, "No .evo files produced"
            evo_path = evo_files[0]

            # Eval
            result = subprocess.run(
                [SNAKE_EVO_BIN, 'evo_eval', evo_path],
                capture_output=True, text=True, timeout=60
            )
            assert result.returncode == 0, (
                f"evo_eval failed (rc={result.returncode})\n"
                f"stderr: {result.stderr[-300:]}"
            )


class TestSnakeEvoModelFormat:
    def test_evo_file_magic_bytes(self):
        """File .evo phải bắt đầu bằng magic bytes SNKEVO1."""
        skip_if_no_binary()
        with tempfile.TemporaryDirectory() as tmpdir:
            result = subprocess.run(
                [SNAKE_EVO_BIN, 'evo_train',
                 '--pop=2', '--episodes=100',
                 '--eval_every=50', '--log_every=50',
                 '--pbt_every=50',
                 f'--out_dir={tmpdir}'],
                capture_output=True, text=True, timeout=120
            )
            if result.returncode != 0:
                import pytest
                pytest.skip(f"evo_train failed, skipping format check")

            evo_files = [os.path.join(tmpdir, f) for f in os.listdir(tmpdir)
                         if f.endswith('.evo')]
            if not evo_files:
                import pytest
                pytest.skip("No .evo files produced")

            with open(evo_files[0], 'rb') as f:
                magic = f.read(8)
            assert magic == b'SNKEVO1\x00', (
                f"Expected magic=SNKEVO1\\x00, got {magic!r}"
            )

    def test_evo_file_loadable_by_server(self):
        """File .evo phải load được bằng EvoModel trong battlesnake_server.py."""
        skip_if_no_binary()
        from battlesnake_server import EvoModel
        with tempfile.TemporaryDirectory() as tmpdir:
            result = subprocess.run(
                [SNAKE_EVO_BIN, 'evo_train',
                 '--pop=2', '--episodes=100',
                 '--eval_every=50', '--log_every=50',
                 '--pbt_every=50',
                 f'--out_dir={tmpdir}'],
                capture_output=True, text=True, timeout=120
            )
            if result.returncode != 0:
                import pytest
                pytest.skip(f"evo_train failed: {result.stderr[-200:]}")

            evo_files = [os.path.join(tmpdir, f) for f in os.listdir(tmpdir)
                         if f.endswith('.evo')]
            if not evo_files:
                import pytest
                pytest.skip("No .evo files produced")

            # Must load without raising
            model = EvoModel(evo_files[0])
            assert model.state_dim == 48
            assert len(model.net_layers) >= 2

            # Must produce valid inference
            state = [0.0] * 48
            best_a, logits = model.forward(state)
            assert 0 <= best_a < 4
            assert len(logits) == 4
