"""Tests for pulselead/loop.py — signal refresh loop runner."""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from pulselead.loop import (
    _ensure_dirs,
    _load_state,
    _log_cycle,
    _save_state,
    run_loop_stdlib,
)


@pytest.fixture
def temp_domain(tmp_path, monkeypatch):
    """Redirect loop outputs to a temp directory."""
    metrics = tmp_path / "metrics"
    metrics.mkdir()
    readme = tmp_path / "README.md"
    readme.write_text("# Test\n## Timeline\n")

    monkeypatch.setattr("pulselead.loop.METRICS_DIR", metrics)
    monkeypatch.setattr("pulselead.loop.DOMAIN_README", readme)
    return tmp_path


class TestInternals:
    def test_ensure_dirs_creates_directory(self, tmp_path, monkeypatch):
        metrics = tmp_path / "metrics"
        monkeypatch.setattr("pulselead.loop.METRICS_DIR", metrics)
        _ensure_dirs()
        assert metrics.exists()

    def test_log_cycle_writes_jsonl(self, temp_domain):
        entry = {"ok": True, "timestamp": "2026-06-21T00:00:00Z", "regime": "BULL"}
        _log_cycle(entry)
        log_path = temp_domain / "metrics" / "loop.jsonl"
        assert log_path.exists()
        lines = log_path.read_text().strip().split("\n")
        assert len(lines) >= 1
        parsed = json.loads(lines[-1])
        assert parsed["ok"] is True
        assert parsed["regime"] == "BULL"

    def test_save_and_load_state(self, temp_domain):
        state = {"run_count": 5, "last_run": "2026-06-21", "last_status": "ok"}
        _save_state(state)
        loaded = _load_state()
        assert loaded["run_count"] == 5
        assert loaded["last_status"] == "ok"

    def test_load_state_returns_defaults_when_missing(self, temp_domain):
        state = _load_state()
        assert "run_count" in state
        assert state["run_count"] == 0


class TestRunLoopStdlib:
    def test_single_cycle_runs(self, temp_domain):
        """Loop with max_runs=1 calls cycle_fn exactly once."""
        call_count = {"n": 0}

        def fake_cycle(state: dict) -> dict:
            call_count["n"] += 1
            return {
                "ok": True,
                "timestamp": "2026-06-21T00:00:00Z",
                "regime": "NEUTRAL",
                "active_signals": 0,
                "fg_value": 50.0,
                "btc_dominance": 50.0,
            }

        run_loop_stdlib(fake_cycle, interval_s=0, max_runs=1)
        assert call_count["n"] == 1

    def test_logs_to_jsonl(self, temp_domain):
        """Loop writes to loop.jsonl after each cycle."""

        def fake_cycle(state: dict) -> dict:
            return {"ok": True, "timestamp": "2026-06-21T00:00:00Z", "active_signals": 1}

        run_loop_stdlib(fake_cycle, interval_s=0, max_runs=1)
        log_path = temp_domain / "metrics" / "loop.jsonl"
        assert log_path.exists()
        assert log_path.stat().st_size > 0

    def test_handles_cycle_error_gracefully(self, temp_domain):
        """A cycle that raises should be caught; loop continues to next run."""

        def failing_cycle(state: dict) -> dict:
            raise RuntimeError("simulated fetch error")

        run_loop_stdlib(failing_cycle, interval_s=0, max_runs=2)
        log_path = temp_domain / "metrics" / "loop.jsonl"
        assert log_path.exists()
        lines = [json.loads(l) for l in log_path.read_text().strip().split("\n") if l]
        assert all(line.get("ok") is False for line in lines)

    def test_state_persisted(self, temp_domain):
        """After loop runs, loop_state.json contains run_count."""

        def fake_cycle(state: dict) -> dict:
            return {"ok": True, "timestamp": "2026-06-21T00:00:00Z"}

        run_loop_stdlib(fake_cycle, interval_s=0, max_runs=3)
        state_path = temp_domain / "metrics" / "loop_state.json"
        assert state_path.exists()
        state = json.loads(state_path.read_text())
        assert state["run_count"] == 3

    def test_multiple_cycles(self, temp_domain):
        """Loop runs exactly N cycles with max_runs=N."""
        call_count = {"n": 0}

        def fake_cycle(state: dict) -> dict:
            call_count["n"] += 1
            return {"ok": True, "timestamp": "2026-06-21T00:00:00Z"}

        run_loop_stdlib(fake_cycle, interval_s=0, max_runs=4)
        assert call_count["n"] == 4


class TestRunCycle:
    def test_run_cycle_returns_dict_when_no_key(self):
        """run_cycle returns an error dict when CMC_API_KEY is missing."""
        from pulselead.loop import run_cycle

        env_backup = os.environ.pop("CMC_API_KEY", None)
        try:
            result = run_cycle({})
            assert isinstance(result, dict)
            assert result.get("ok") is False
            assert "error" in result
        finally:
            if env_backup:
                os.environ["CMC_API_KEY"] = env_backup
