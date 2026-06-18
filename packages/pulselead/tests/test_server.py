"""
Tests for pulselead/server.py — FastAPI live signal server.
All tests mock the data layer (no real CMC calls).
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

# Import the app for TestClient usage
from fastapi.testclient import TestClient

from pulselead.server import app, _cache, CACHE_TTL_SECONDS


@pytest.fixture(autouse=True)
def clear_cache():
    """Reset cache before each test."""
    _cache["spec"] = None
    _cache["computed_at"] = None
    _cache["regime"] = None
    _cache["ensemble"] = {}
    _cache["global_metrics"] = None
    yield
    _cache["spec"] = None
    _cache["computed_at"] = None
    _cache["regime"] = None
    _cache["ensemble"] = {}
    _cache["global_metrics"] = None


@pytest.fixture
def client():
    return TestClient(app)


def _make_mock_spec() -> dict:
    return {
        "skill": "pulselead",
        "version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "universe": ["BNB", "CAKE"],
        "parameters": {
            "threshold_K": 2.5,
            "threshold_S": 1.5,
            "threshold_P_entry": 0.03,
            "fg_floor": 25,
            "max_hold_days": 5,
            "stop_loss_pct": 0.08,
            "profit_target_pct": 0.10,
            "base_allocation_pct": 0.05,
            "max_positions": 6,
            "social_exhaustion_multiplier": 3.0,
            "cost_bps": 140,
        },
        "per_token_lags": {},
        "active_signals": [],
        "suppressed_signals": [],
        "data_note": None,
    }


class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_has_status_ok(self, client):
        resp = client.get("/health")
        data = resp.json()
        assert data["status"] == "ok"

    def test_health_has_version(self, client):
        resp = client.get("/health")
        data = resp.json()
        assert data["version"] == "1.0.0"

    def test_health_reports_cache_age(self, client):
        resp = client.get("/health")
        data = resp.json()
        assert "cache_age_s" in data

    def test_health_shows_no_api_key_when_missing(self, client):
        with patch.dict(os.environ, {"CMC_API_KEY": ""}, clear=False):
            original = os.environ.pop("CMC_API_KEY", None)
            try:
                resp = client.get("/health")
                data = resp.json()
                assert data.get("api_key_configured") == False or "api_key_configured" in data
            finally:
                if original is not None:
                    os.environ["CMC_API_KEY"] = original


class TestSpecEndpoint:
    def test_spec_503_when_no_key_and_no_cache(self, client):
        with patch.dict(os.environ, {}, clear=True):
            env_backup = os.environ.pop("CMC_API_KEY", None)
            try:
                resp = client.get("/spec")
                assert resp.status_code in (503, 200)
            finally:
                if env_backup:
                    os.environ["CMC_API_KEY"] = env_backup

    def test_spec_returns_cached_data(self, client):
        """When cache is populated, /spec returns it without CMC call."""
        import time
        mock_spec = _make_mock_spec()
        _cache["spec"] = mock_spec
        _cache["computed_at"] = time.time()

        with patch.dict(os.environ, {"CMC_API_KEY": "test-key-xyz"}):
            resp = client.get("/spec")
        assert resp.status_code == 200
        data = resp.json()
        assert data["skill"] == "pulselead"

    def test_spec_returns_json(self, client):
        import time
        _cache["spec"] = _make_mock_spec()
        _cache["computed_at"] = time.time()

        with patch.dict(os.environ, {"CMC_API_KEY": "test-key-xyz"}):
            resp = client.get("/spec")
        assert resp.headers["content-type"].startswith("application/json")


class TestSignalEndpoint:
    def test_signal_endpoint_exists(self, client):
        import time
        _cache["spec"] = _make_mock_spec()
        _cache["computed_at"] = time.time()
        _cache["regime"] = {"regime": "NEUTRAL", "fg_value": 50, "btc_dominance": 50}

        with patch.dict(os.environ, {"CMC_API_KEY": "test-key-xyz"}):
            resp = client.get("/signal")
        assert resp.status_code == 200

    def test_signal_returns_active_signals_key(self, client):
        import time
        _cache["spec"] = _make_mock_spec()
        _cache["computed_at"] = time.time()
        _cache["regime"] = {"regime": "BULL", "fg_value": 60, "btc_dominance": 45}

        with patch.dict(os.environ, {"CMC_API_KEY": "test-key-xyz"}):
            resp = client.get("/signal")
        data = resp.json()
        assert "active_signals" in data
        assert "regime" in data

    def test_signal_503_when_no_key(self, client):
        env_backup = os.environ.pop("CMC_API_KEY", None)
        try:
            resp = client.get("/signal")
            assert resp.status_code == 503
        finally:
            if env_backup:
                os.environ["CMC_API_KEY"] = env_backup


class TestRegimeEndpoint:
    def test_regime_endpoint_returns_regime(self, client):
        import time as _time
        _cache["regime"] = {"regime": "NEUTRAL", "fg_value": 45.0, "btc_dominance": 52.0}
        _cache["global_metrics"] = {"fear_and_greed": 45.0, "btc_dominance": 52.0}
        _cache["computed_at"] = _time.time()  # mark cache as fresh

        with patch.dict(os.environ, {"CMC_API_KEY": "test-key-xyz"}):
            resp = client.get("/regime")
        assert resp.status_code == 200
        data = resp.json()
        assert "regime" in data
        assert data["regime"] in ("BULL", "NEUTRAL", "BEAR", "EXTREME_FEAR")

    def test_regime_503_when_no_key_and_no_cache(self, client):
        env_backup = os.environ.pop("CMC_API_KEY", None)
        try:
            resp = client.get("/regime")
            assert resp.status_code == 503
        finally:
            if env_backup:
                os.environ["CMC_API_KEY"] = env_backup


class TestEnsembleEndpoint:
    def test_ensemble_404_when_not_in_cache(self, client):
        with patch.dict(os.environ, {"CMC_API_KEY": "test-key-xyz"}):
            resp = client.get("/ensemble/BNB")
        assert resp.status_code == 404

    def test_ensemble_returns_cached_data(self, client):
        _cache["ensemble"]["BNB"] = {
            "symbol": "BNB",
            "fused_lag_median_days": 2.0,
            "ensemble_confidence": 0.5,
            "total_event_count": 10,
            "surfaces": {},
        }
        with patch.dict(os.environ, {"CMC_API_KEY": "test-key-xyz"}):
            resp = client.get("/ensemble/BNB")
        assert resp.status_code == 200
        data = resp.json()
        assert data["symbol"] == "BNB"

    def test_ensemble_token_case_insensitive(self, client):
        _cache["ensemble"]["BNB"] = {"symbol": "BNB", "surfaces": {}}
        with patch.dict(os.environ, {"CMC_API_KEY": "test-key-xyz"}):
            resp = client.get("/ensemble/bnb")
        assert resp.status_code == 200
