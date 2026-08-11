from __future__ import annotations

import numpy as np
import pytest

import gc_mbo.minute_policy as minute_policy
from gc_mbo.minute_policy import MinuteBoundaryPolicy


def test_exit_prices_use_crossing_side_of_real_bbo() -> None:
    assert MinuteBoundaryPolicy.exit_price(1, bid=4250.10, ask=4250.23) == 4250.10
    assert MinuteBoundaryPolicy.exit_price(-1, bid=4250.10, ask=4250.23) == 4250.23


def test_time_augmentation_is_deterministic() -> None:
    base = np.array([1.0, 2.0], dtype=np.float32)
    ts = 1_780_310_400_000_000_000
    first = MinuteBoundaryPolicy.augment_features(base, ts)
    second = MinuteBoundaryPolicy.augment_features(base, ts)
    np.testing.assert_array_equal(first, second)
    assert first.shape == (6,)


class _FakeBooster:
    def load_model(self, _path) -> None:
        return None

    def inplace_predict(self, features, iteration_range):
        assert features.shape[0] == 1
        assert iteration_range == (0, 15)
        return np.array([0.0], dtype=np.float32)


def test_runtime_uses_configured_60s_exit_and_ask_entry(monkeypatch) -> None:
    monkeypatch.setattr(minute_policy.xgb, "Booster", _FakeBooster)
    policy = MinuteBoundaryPolicy("ignored.ubj", exit_seconds=60)
    decision = policy.try_entry(
        ts_ns=1_780_310_400_000_000_000,
        episode_id=5,
        direction=1,
        retrace_ticks=2.0,
        base_features=np.zeros(3, dtype=np.float32),
        bid=4250.10,
        ask=4250.23,
        position_is_open=False,
    )
    assert decision is not None
    assert decision.execution_price == 4250.23
    assert decision.exit_due_ts_ns - decision.entry_ts_ns == 60_000_000_000


def test_runtime_defaults_to_long_only(monkeypatch) -> None:
    monkeypatch.setattr(minute_policy.xgb, "Booster", _FakeBooster)
    policy = MinuteBoundaryPolicy("ignored.ubj")
    decision = policy.try_entry(
        ts_ns=1_780_310_400_000_000_000,
        episode_id=6,
        direction=-1,
        retrace_ticks=2.0,
        base_features=np.zeros(3, dtype=np.float32),
        bid=4250.10,
        ask=4250.23,
        position_is_open=False,
    )
    assert decision is None


def test_runtime_rejects_invalid_exit_horizon(monkeypatch) -> None:
    monkeypatch.setattr(minute_policy.xgb, "Booster", _FakeBooster)
    with pytest.raises(ValueError, match="positive"):
        MinuteBoundaryPolicy("ignored.ubj", exit_seconds=0)
