from __future__ import annotations

import numpy as np

from gc_mbo.flat_vwap_reversion import (
    evaluate_reversion,
    first_crossing,
    price_is_beyond_rolling_away_from_session,
)
from gc_mbo.multiscale_vwap import ScaleSeries


def series(mid: np.ndarray, rolling: np.ndarray, session: np.ndarray) -> ScaleSeries:
    bid = mid - 0.05
    ask = mid + 0.05
    return ScaleSeries(
        window_seconds=1200,
        mechanical_horizon_seconds=300,
        segment_start=np.zeros(len(mid), dtype=np.int64),
        mid=mid,
        bid=bid,
        ask=ask,
        vwap=rolling,
        session_vwap=session,
        mechanical_vwap=rolling.copy(),
        valid=np.ones(len(mid), dtype=np.bool_),
    )


def test_away_from_session_requires_session_rolling_price_order() -> None:
    actual = price_is_beyond_rolling_away_from_session(
        series(
            np.array([12.0, 8.0, 11.0]),
            np.array([10.0, 10.0, 10.0]),
            np.array([8.0, 12.0, 12.0]),
        )
    )
    assert actual.tolist() == [True, True, False]


def test_first_crossing_returns_first_opposite_side_row() -> None:
    mid = np.array([12.0, 11.0, 10.2, 9.9, 10.1])
    line = np.full(len(mid), 10.0)
    assert first_crossing(mid, line, entry_index=0, orientation=1, maximum_index=4) == (3, True)


def test_short_uses_bid_entry_and_ask_exit_with_commission() -> None:
    item = series(
        np.array([12.0, 11.0, 9.9]),
        np.array([10.0, 10.0, 10.0]),
        np.array([8.0, 8.0, 8.0]),
    )
    outcome = evaluate_reversion(item, item.vwap, signal_index=0, maximum_index=2)
    assert outcome is not None and outcome.crossed and outcome.direction == -1
    assert np.isclose(outcome.entry_price, 11.95)
    assert np.isclose(outcome.exit_price, 9.95)
    assert abs(outcome.net_pnl_usd - 1.5) < 1e-12
