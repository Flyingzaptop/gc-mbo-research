from __future__ import annotations

import numpy as np

from gc_mbo.binary import CADENCE_DTYPE
from gc_mbo.dataset import cadence_features
import gc_mbo.vwap_entry as vwap_entry


def synthetic_cadence(rows: int = 240) -> np.ndarray:
    rng = np.random.default_rng(20260806)
    data = np.zeros(rows, dtype=CADENCE_DTYPE)
    data["ts"] = np.arange(rows, dtype=np.int64) * 1_000_000_000
    data["bid_px"] = 4_200_000_000_000 + np.cumsum(
        rng.integers(-1, 2, size=rows, dtype=np.int64)
    ) * 100_000_000
    data["ask_px"] = data["bid_px"] + 100_000_000
    for suffix in ("1", "5", "10"):
        data[f"bid_size_{suffix}"] = rng.integers(1, 500, size=rows)
        data[f"ask_size_{suffix}"] = rng.integers(1, 500, size=rows)
        data[f"bid_count_{suffix}"] = rng.integers(1, 50, size=rows)
        data[f"ask_count_{suffix}"] = rng.integers(1, 50, size=rows)
    for name in (
        "add_bid",
        "add_ask",
        "cancel_bid",
        "cancel_ask",
        "trade_buy",
        "trade_sell",
        "count_add",
        "count_cancel",
        "count_modify",
        "count_trade",
        "count_fill",
        "count_all",
    ):
        data[name] = rng.integers(0, 100, size=rows)
    data["modify_bid_delta"] = rng.integers(-100, 100, size=rows)
    data["modify_ask_delta"] = rng.integers(-100, 100, size=rows)
    volume = data["trade_buy"].astype(np.float64) + data["trade_sell"]
    data["trade_notional"] = (volume * (data["bid_px"] + data["ask_px"]) * 0.5).astype(
        np.int64
    )
    data["session_volume"] = np.cumsum(volume).astype(np.uint64)
    data["session_notional"] = np.cumsum(data["trade_notional"]).astype(np.int64)
    return data


def test_cadence_features_do_not_depend_on_future_rows() -> None:
    rows = synthetic_cadence()
    cutoff = 150
    expected = cadence_features(rows)[: cutoff + 1]
    changed = rows.copy()
    # Replace the entire future with extreme but valid values. Features through
    # cutoff must remain bit-identical if every transform is backward-looking.
    changed["bid_px"][cutoff + 1 :] += 500_000_000_000
    changed["ask_px"][cutoff + 1 :] += 800_000_000_000
    for name in changed.dtype.names:
        if name in {"ts", "bid_px", "ask_px"}:
            continue
        if np.issubdtype(changed.dtype[name], np.number):
            changed[name][cutoff + 1 :] = 0
    actual = cadence_features(changed)[: cutoff + 1]
    np.testing.assert_array_equal(actual, expected)


def test_vwap_candidate_features_do_not_depend_on_future_episode(
    monkeypatch,
) -> None:
    rows = np.zeros(1_200, dtype=CADENCE_DTYPE)
    rows["ts"] = np.arange(len(rows), dtype=np.int64) * 1_000_000_000
    rows["symbol"] = 1
    rows["book_valid"] = 1
    rows["bid_px"] = 99_950_000_000
    rows["ask_px"] = 100_050_000_000
    for suffix in ("1", "5", "10"):
        rows[f"bid_size_{suffix}"] = 100
        rows[f"ask_size_{suffix}"] = 100
        rows[f"bid_count_{suffix}"] = 10
        rows[f"ask_count_{suffix}"] = 10
    rows["trade_buy"] = 1
    rows["count_all"] = 1
    prices = np.full(len(rows), 100_000_000_000, dtype=np.int64)
    prices[300:500] = 102_000_000_000
    prices[500:700] = 98_000_000_000
    prices[700:900] = 103_000_000_000
    prices[900:] = 97_000_000_000
    rows["trade_notional"] = prices

    monkeypatch.setattr(vwap_entry, "load_cadence", lambda _: rows)
    original = vwap_entry.build_candidates("synthetic", 202601)
    decision_ts = 850 * 1_000_000_000
    original_index = int(np.flatnonzero(original.ts == decision_ts)[0])

    changed = rows.copy()
    changed["trade_notional"][851:1_000] = 95_000_000_000
    changed["trade_notional"][1_000:] = 105_000_000_000
    changed["bid_size_1"][851:] = 999
    monkeypatch.setattr(vwap_entry, "load_cadence", lambda _: changed)
    mutated = vwap_entry.build_candidates("synthetic", 202601)
    mutated_index = int(np.flatnonzero(mutated.ts == decision_ts)[0])

    assert original.direction[original_index] == mutated.direction[mutated_index]
    np.testing.assert_array_equal(
        original.features[original_index], mutated.features[mutated_index]
    )
