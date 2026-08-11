from __future__ import annotations

import numpy as np

from gc_mbo.binary import CADENCE_DTYPE
from gc_mbo.mbo_lines import TICK_SIZE
from gc_mbo.state_transition import gap_crossings, meeting_outcome, purge_indices


def rows(count: int = 1000) -> np.ndarray:
    out = np.zeros(count, dtype=CADENCE_DTYPE)
    out["ts"] = np.arange(1, count + 1, dtype=np.uint64) * 1_000_000_000
    out["symbol"] = 1
    out["bid_px"] = 100_000_000_000
    out["ask_px"] = 100_200_000_000
    out["bid_size_1"] = out["ask_size_1"] = 10
    out["bid_size_5"] = out["ask_size_5"] = 50
    out["bid_size_10"] = out["ask_size_10"] = 100
    out["book_valid"] = 1
    out["trade_buy"] = 1
    out["trade_notional"] = 100_100_000_000
    out["session_volume"] = np.arange(1, count + 1)
    out["session_notional"] = np.arange(1, count + 1) * 100_100_000_000.0
    return out


def test_purge_is_per_symbol_and_time() -> None:
    data = rows(20)
    data["symbol"][10:] = 2
    result = purge_indices(data, np.array([1, 3, 11, 13]), 5)
    assert result.tolist() == [1, 11]


def test_gap_crossing_is_upward_and_purged() -> None:
    from gc_mbo.state_transition import build_state_series

    data = rows()
    data["bid_px"][350:] -= 300_000_000
    data["ask_px"][350:] -= 300_000_000
    series = build_state_series(data)
    found = gap_crossings(data, series, 2.0, horizon_seconds=300, purge_seconds=600)
    assert found.tolist() == [350]


def test_meeting_contribution_classification() -> None:
    from gc_mbo.state_transition import build_state_series

    data = rows()
    data["bid_px"][350:355] -= 300_000_000
    data["ask_px"][350:355] -= 300_000_000
    series = build_state_series(data)
    result = meeting_outcome(data, series, 350, horizon_seconds=20)
    assert result["met"]
    assert result["class"] == "price-led"
    assert result["price_convergence_ticks"] >= 2.9

