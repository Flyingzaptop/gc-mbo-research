from __future__ import annotations

import json
import numpy as np

import gc_mbo.demo_policy as demo_policy
from gc_mbo.demo_policy import StrictConsensusPolicy


class _FakeXgb:
    def load_model(self, _path) -> None:
        return None

    def inplace_predict(self, features, iteration_range):
        assert features.shape == (1, 54)
        assert iteration_range == (0, 15)
        return np.array([0.2], dtype=np.float32)


class _FakeLstm:
    def __init__(self, model_paths, thresholds, device=None) -> None:
        self.thresholds = thresholds

    def scores(self, sequence, static):
        assert sequence.shape == (120, 49)
        assert static.shape == (54,)
        return (0.2, 0.2, 0.2)


class _TwoOfThreeLstm(_FakeLstm):
    def scores(self, sequence, static):
        return (0.2, 0.2, 0.0)


def test_strict_demo_policy_enters_only_on_same_first_crossing(monkeypatch) -> None:
    monkeypatch.setattr(demo_policy.xgb, "Booster", _FakeXgb)
    monkeypatch.setattr(demo_policy, "ContextLSTMEnsemble", _FakeLstm)
    policy = StrictConsensusPolicy(
        xgb_model_path="ignored.ubj",
        lstm_model_paths=("a.pt", "b.pt", "c.pt"),
        lstm_thresholds=(0.1, 0.1, 0.1),
    )
    decision = policy.try_entry(
        ts_ns=1_780_310_400_000_000_000,
        episode_id=9,
        direction=1,
        retrace_ticks=2.0,
        armed_wait_seconds=40.0,
        base_features=np.zeros(50, dtype=np.float32),
        cadence_sequence=np.zeros((120, 49), dtype=np.float32),
        bid=4250.10,
        ask=4250.23,
        position_is_open=False,
    )
    assert decision is not None
    assert decision.execution_price == 4250.23
    assert decision.exit_due_ts_ns - decision.entry_ts_ns == 60_000_000_000
    assert policy.exit_price(4251.0, 4251.2) == 4251.0

    duplicate = policy.try_entry(
        ts_ns=1_780_310_460_000_000_000,
        episode_id=9,
        direction=1,
        retrace_ticks=2.0,
        armed_wait_seconds=100.0,
        base_features=np.zeros(50, dtype=np.float32),
        cadence_sequence=np.zeros((120, 49), dtype=np.float32),
        bid=4250.10,
        ask=4250.23,
        position_is_open=False,
    )
    assert duplicate is None


def test_strict_demo_policy_rejects_short_before_scoring(monkeypatch) -> None:
    monkeypatch.setattr(demo_policy.xgb, "Booster", _FakeXgb)
    monkeypatch.setattr(demo_policy, "ContextLSTMEnsemble", _FakeLstm)
    policy = StrictConsensusPolicy(
        xgb_model_path="ignored.ubj",
        lstm_model_paths=("a.pt", "b.pt", "c.pt"),
        lstm_thresholds=(0.1, 0.1, 0.1),
    )
    assert (
        policy.try_entry(
            ts_ns=1_780_310_400_000_000_000,
            episode_id=10,
            direction=-1,
            retrace_ticks=2.0,
            armed_wait_seconds=40.0,
            base_features=np.zeros(50, dtype=np.float32),
            cadence_sequence=np.zeros((120, 49), dtype=np.float32),
            bid=4250.10,
            ask=4250.23,
            position_is_open=False,
        )
        is None
    )
    bad_features = np.zeros(50, dtype=np.float32)
    bad_features[0] = np.nan
    assert (
        policy.try_entry(
            ts_ns=1_780_310_400_000_000_000,
            episode_id=10,
            direction=1,
            retrace_ticks=2.0,
            armed_wait_seconds=40.0,
            base_features=bad_features,
            cadence_sequence=np.zeros((120, 49), dtype=np.float32),
            bid=4250.10,
            ask=4250.23,
            position_is_open=False,
        )
        is None
    )


def test_strict_demo_policy_loads_config(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(demo_policy.xgb, "Booster", _FakeXgb)
    monkeypatch.setattr(demo_policy, "ContextLSTMEnsemble", _FakeLstm)
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    path = config_dir / "policy.json"
    path.write_text(
        json.dumps(
            {
                "exit_seconds": 60,
                "minimum_lstm_votes": 2,
                "minimum_armed_wait_seconds": 30,
                "minimum_retrace_ticks": 2.5,
                "last_allowed_utc_hour": 14,
                "feature_semantics": demo_policy.ALL_TRADE_VWAP,
                "xgboost": {
                    "model_path": "x.ubj",
                    "best_iteration": 14,
                    "threshold": -0.123,
                },
                "context_lstm": [
                    {"model_path": "a.pt", "threshold": 0.1},
                    {"model_path": "b.pt", "threshold": 0.1},
                    {"model_path": "c.pt", "threshold": 0.1},
                ],
            }
        ),
        encoding="utf-8",
    )
    policy = StrictConsensusPolicy.from_config(path, device="cpu")
    assert policy.exit_seconds == 60
    assert policy.xgb_best_iteration == 14
    assert policy.xgb_threshold == -0.123
    assert policy.minimum_lstm_votes == 2
    assert policy.minimum_armed_wait_seconds == 30
    assert policy.minimum_retrace_ticks == 2.5
    assert policy.last_allowed_utc_hour == 14
    assert policy.feature_semantics == demo_policy.ALL_TRADE_VWAP


def test_demo_policy_accepts_two_of_three_lstm_votes(monkeypatch) -> None:
    monkeypatch.setattr(demo_policy.xgb, "Booster", _FakeXgb)
    monkeypatch.setattr(demo_policy, "ContextLSTMEnsemble", _TwoOfThreeLstm)
    policy = StrictConsensusPolicy(
        xgb_model_path="ignored.ubj",
        lstm_model_paths=("a.pt", "b.pt", "c.pt"),
        lstm_thresholds=(0.1, 0.1, 0.1),
        minimum_lstm_votes=2,
    )
    decision = policy.try_entry(
        ts_ns=1_780_310_400_000_000_000,
        episode_id=11,
        direction=1,
        retrace_ticks=2.0,
        armed_wait_seconds=40.0,
        base_features=np.zeros(50, dtype=np.float32),
        cadence_sequence=np.zeros((120, 49), dtype=np.float32),
        bid=4250.10,
        ask=4250.23,
        position_is_open=False,
    )
    assert decision is not None


def test_demo_policy_consumes_and_skips_early_consensus(monkeypatch) -> None:
    monkeypatch.setattr(demo_policy.xgb, "Booster", _FakeXgb)
    monkeypatch.setattr(demo_policy, "ContextLSTMEnsemble", _FakeLstm)
    policy = StrictConsensusPolicy(
        xgb_model_path="ignored.ubj",
        lstm_model_paths=("a.pt", "b.pt", "c.pt"),
        lstm_thresholds=(0.1, 0.1, 0.1),
        minimum_armed_wait_seconds=30,
    )
    common = {
        "episode_id": 12,
        "direction": 1,
        "retrace_ticks": 2.0,
        "base_features": np.zeros(50, dtype=np.float32),
        "cadence_sequence": np.zeros((120, 49), dtype=np.float32),
        "bid": 4250.10,
        "ask": 4250.23,
        "position_is_open": False,
    }
    assert (
        policy.try_entry(
            ts_ns=1_780_310_400_000_000_000,
            armed_wait_seconds=10.0,
            **common,
        )
        is None
    )
    assert (
        policy.try_entry(
            ts_ns=1_780_310_460_000_000_000,
            armed_wait_seconds=70.0,
            **common,
        )
        is None
    )


def test_demo_policy_uses_configurable_xgb_threshold(monkeypatch) -> None:
    monkeypatch.setattr(demo_policy.xgb, "Booster", _FakeXgb)
    monkeypatch.setattr(demo_policy, "ContextLSTMEnsemble", _FakeLstm)
    policy = StrictConsensusPolicy(
        xgb_model_path="ignored.ubj",
        lstm_model_paths=("a.pt", "b.pt", "c.pt"),
        lstm_thresholds=(0.1, 0.1, 0.1),
        xgb_threshold=0.3,
    )
    assert (
        policy.try_entry(
            ts_ns=1_780_310_400_000_000_000,
            episode_id=13,
            direction=1,
            retrace_ticks=2.0,
            armed_wait_seconds=40.0,
            base_features=np.zeros(50, dtype=np.float32),
            cadence_sequence=np.zeros((120, 49), dtype=np.float32),
            bid=4250.10,
            ask=4250.23,
            position_is_open=False,
        )
        is None
    )
