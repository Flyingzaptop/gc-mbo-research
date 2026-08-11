from __future__ import annotations

import numpy as np

from gc_mbo.binary import CADENCE_DTYPE
from gc_mbo.dataset import PRICE_SCALE
from gc_mbo.multiscale_vwap import build_scale_series


def synthetic_rows(count: int = 1500) -> np.ndarray:
    rng = np.random.default_rng(29)
    rows = np.zeros(count, dtype=CADENCE_DTYPE)
    rows["ts"] = np.arange(count, dtype=np.uint64) * 1_000_000_000
    rows["symbol"] = 1
    rows["book_valid"] = 1
    mid = 4200.0 + np.cumsum(rng.choice([-0.1, 0.0, 0.1], size=count))
    rows["bid_px"] = ((mid - 0.05) * PRICE_SCALE).astype(np.int64)
    rows["ask_px"] = ((mid + 0.05) * PRICE_SCALE).astype(np.int64)
    volume = rng.integers(1, 6, size=count).astype(np.uint64)
    rows["trade_buy"] = volume
    rows["trade_notional"] = volume * mid * PRICE_SCALE
    rows["session_volume"] = np.cumsum(volume)
    rows["session_notional"] = np.cumsum(rows["trade_notional"])
    return rows


def test_generic_vwap_and_mechanical_projection_are_causal() -> None:
    rows = synthetic_rows()
    cutoff = 1100
    expected = build_scale_series(rows, 900)
    changed = rows.copy()
    price_shift = int(1000 * PRICE_SCALE)
    changed["bid_px"][cutoff + 1 :] += price_shift
    changed["ask_px"][cutoff + 1 :] += price_shift
    changed["trade_notional"][cutoff + 1 :] += price_shift
    # Rebuild the cumulative counters after the mutation.
    changed["session_notional"] = np.cumsum(changed["trade_notional"])
    actual = build_scale_series(changed, 900)
    np.testing.assert_array_equal(expected.vwap[: cutoff + 1], actual.vwap[: cutoff + 1])
    np.testing.assert_array_equal(
        expected.mechanical_vwap[: cutoff + 1], actual.mechanical_vwap[: cutoff + 1]
    )
    assert expected.mechanical_horizon_seconds == 225
