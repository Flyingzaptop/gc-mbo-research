from __future__ import annotations

import numpy as np

from gc_mbo.binary import CADENCE_DTYPE
from gc_mbo.dataset import PRICE_SCALE
from gc_mbo.mechanical_divergence import (
    detect_mechanical_divergence_episodes,
    finalize_projection_error,
    projection_error_terms,
    session_topology,
)
from gc_mbo.multiscale_vwap import build_scale_series


def synthetic_rows(count: int = 1800) -> np.ndarray:
    rows = np.zeros(count, dtype=CADENCE_DTYPE)
    rows["ts"] = np.arange(count, dtype=np.uint64) * 1_000_000_000
    rows["symbol"] = 1
    rows["book_valid"] = 1
    mid = 4200.0 + 0.002 * np.arange(count)
    rows["bid_px"] = ((mid - 0.05) * PRICE_SCALE).astype(np.int64)
    rows["ask_px"] = ((mid + 0.05) * PRICE_SCALE).astype(np.int64)
    rows["trade_buy"] = 1
    rows["trade_notional"] = (mid * PRICE_SCALE).astype(np.uint64)
    rows["session_volume"] = np.arange(1, count + 1, dtype=np.uint64)
    rows["session_notional"] = np.cumsum(rows["trade_notional"])
    return rows


def test_session_topology_is_mutually_exclusive() -> None:
    actual = session_topology(
        np.array([10.0, 10.0, 10.0]),
        np.array([8.0, 8.0, 8.0]),
        np.array([9.0, 12.0, 7.0]),
    )
    assert actual.tolist() == [
        "between_price_and_rolling",
        "beyond_price",
        "beyond_rolling",
    ]


def test_projection_error_statistics_are_finite() -> None:
    rows = synthetic_rows()
    series = build_scale_series(rows, 900)
    result = finalize_projection_error(projection_error_terms(rows, series))
    assert result["rows"] > 0
    assert np.isfinite(result["baseline_mae_ticks"])
    assert np.isfinite(result["projection_mae_ticks"])
    assert -1.0 <= result["correlation"] <= 1.0


def test_detector_returns_well_formed_arrays() -> None:
    rows = synthetic_rows()
    series = build_scale_series(rows, 900)
    episodes = detect_mechanical_divergence_episodes(rows, series)
    assert len(episodes.raw_start) == len(episodes.confirm) == len(episodes.end)
    assert np.all(episodes.raw_start <= episodes.confirm)
    assert np.all(episodes.confirm < episodes.end)
