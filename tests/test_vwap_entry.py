import numpy as np

from gc_mbo.binary import CADENCE_DTYPE
from gc_mbo.vwap_entry import (
    ALL_TRADE_VWAP,
    CandidateSet,
    SIDE_RESOLVED_VWAP,
    _execution_prices,
    _rolling_sum,
    _segments,
    _timing_target,
    _vwap_trade_totals,
    select_first_entries,
    simulate,
)


def test_all_trade_vwap_recovers_unknown_side_volume_from_session_counters():
    rows = np.zeros(6, dtype=CADENCE_DTYPE)
    rows["trade_buy"] = [1, 1, 0, 1, 1, 1]
    rows["trade_sell"] = 0
    rows["trade_notional"] = [100, 101, 0, 103, 104, 105]
    rows["session_volume"] = [1, 2, 4, 5, 1, 2]
    rows["session_notional"] = [100, 201, 405, 508, 104, 209]
    segment_start = np.zeros(6, dtype=np.int64)

    side_volume, side_notional = _vwap_trade_totals(
        rows, segment_start, SIDE_RESOLVED_VWAP
    )
    all_volume, all_notional = _vwap_trade_totals(
        rows, segment_start, ALL_TRADE_VWAP
    )

    np.testing.assert_array_equal(side_volume, [1, 1, 0, 1, 1, 1])
    np.testing.assert_array_equal(side_notional, [100, 101, 0, 103, 104, 105])
    np.testing.assert_array_equal(all_volume, [1, 1, 2, 1, 1, 1])
    np.testing.assert_array_equal(all_notional, [100, 101, 204, 103, 104, 105])


def test_rolling_sum_resets_at_time_gap():
    ts = np.array([0, 1, 2, 10, 11], dtype=np.int64) * 1_000_000_000
    symbol = np.ones(5, dtype=np.uint64)
    starts, ids = _segments(ts, symbol)
    result = _rolling_sum(np.ones(5), 3, starts)
    np.testing.assert_array_equal(starts, [0, 0, 0, 3, 3])
    np.testing.assert_array_equal(ids, [0, 0, 0, 1, 1])
    np.testing.assert_array_equal(result, [1, 2, 3, 1, 2])


def test_simulation_uses_fixed_001_lot_ctrader_bid_ask_and_027_commission():
    candidates = CandidateSet(
        features=np.empty((2, 0), dtype=np.float32),
        feature_names=(),
        ts=np.array([1, 2], dtype=np.int64),
        raw_index=np.array([0, 1], dtype=np.int64),
        crossing_index=np.array([1, 1], dtype=np.int64),
        episode=np.array([1, 2], dtype=np.int64),
        entry_mid=np.array([4_000.0, 4_000.0]),
        exit_mid=np.array([4_001.0, 3_999.0]),
        entry_bid=np.array([3_999.985, 3_999.985]),
        entry_ask=np.array([4_000.015, 4_000.015]),
        exit_bid=np.array([4_000.985, 3_998.985]),
        exit_ask=np.array([4_001.015, 3_999.015]),
        entry_px=np.array([4_000.015, 4_000.015]),
        exit_px=np.array([4_000.985, 3_998.985]),
        direction=np.array([1, 1], dtype=np.int8),
        gross_ticks=np.array([9.0, -11.0], dtype=np.float32),
        net_ticks=np.array([7.0, -13.0], dtype=np.float32),
        timing_label=np.array([True, False]),
        regret_ticks=np.zeros(2, dtype=np.float32),
        retrace_ticks=np.array([1.0, 2.0], dtype=np.float32),
        armed_wait_seconds=np.array([3.0, 4.0], dtype=np.float32),
        sample_weight=np.ones(2, dtype=np.float32),
    )
    result, ledger = simulate(candidates, np.array([0, 1]))
    assert ledger[0]["position_lots"] == 0.01
    assert ledger[0]["quantity_oz"] == 1.0
    assert np.isclose(ledger[0]["pnl"], 0.70)
    assert np.isclose(ledger[1]["pnl"], -1.30)
    assert np.isclose(result["final_bank"], 999.40)


def test_execution_prices_use_ctrader_ask_bid_for_long_and_bid_ask_for_short():
    entry_bid, entry_ask, exit_bid, exit_ask, entry, exit_ = _execution_prices(
        np.array([1, -1]),
        np.array([100.0, 100.0]),
        np.array([102.0, 99.0]),
        spread_usd=0.03,
    )
    np.testing.assert_allclose(entry_bid, [99.985, 99.985])
    np.testing.assert_allclose(entry_ask, [100.015, 100.015])
    np.testing.assert_allclose(exit_bid, [101.985, 98.985])
    np.testing.assert_allclose(exit_ask, [102.015, 99.015])
    np.testing.assert_allclose(entry, [100.015, 99.985])
    np.testing.assert_allclose(exit_, [101.985, 99.015])


def test_timing_target_marks_only_profitable_near_best_entries():
    labels, regret = _timing_target(
        np.array([1, 1, 1, 2, 2]),
        np.array([1.0, 3.0, 2.0, -1.0, 1.0]),
        tolerance_ticks=0.5,
    )
    np.testing.assert_array_equal(labels, [False, True, False, False, True])
    np.testing.assert_array_equal(regret, [2.0, 0.0, 1.0, 2.0, 0.0])


def test_entry_waits_for_one_tick_retrace_confirmation():
    candidates = CandidateSet(
        features=np.empty((3, 0), dtype=np.float32),
        feature_names=(),
        ts=np.array([1, 2, 3], dtype=np.int64),
        raw_index=np.array([0, 1, 2], dtype=np.int64),
        crossing_index=np.array([2, 2, 2], dtype=np.int64),
        episode=np.array([1, 1, 1], dtype=np.int64),
        entry_mid=np.ones(3),
        exit_mid=np.ones(3),
        entry_bid=np.ones(3),
        entry_ask=np.ones(3),
        exit_bid=np.ones(3),
        exit_ask=np.ones(3),
        entry_px=np.ones(3),
        exit_px=np.ones(3),
        direction=np.ones(3, dtype=np.int8),
        gross_ticks=np.ones(3, dtype=np.float32),
        net_ticks=np.ones(3, dtype=np.float32),
        timing_label=np.ones(3, dtype=bool),
        regret_ticks=np.zeros(3, dtype=np.float32),
        retrace_ticks=np.array([0.0, 0.5, 1.0], dtype=np.float32),
        armed_wait_seconds=np.arange(3, dtype=np.float32),
        sample_weight=np.ones(3, dtype=np.float32),
    )
    selected = select_first_entries(candidates, np.ones(3), threshold=0.5)
    np.testing.assert_array_equal(selected, [2])
