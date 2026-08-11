import pytest

from gc_mbo.execution_state import FixedHorizonExecutionState
from gc_mbo.minute_policy import EntryDecision


def entry(direction: int = 1) -> EntryDecision:
    return EntryDecision(
        direction=direction,
        execution_price=4250.20 if direction > 0 else 4250.10,
        score=0.2,
        episode_id=1,
        entry_ts_ns=1_000_000_000,
        exit_due_ts_ns=61_000_000_000,
    )


def test_fixed_horizon_closes_long_at_bid_and_subtracts_commission() -> None:
    state = FixedHorizonExecutionState(commission_usd_per_million=25.0)
    state.open(entry())
    assert state.position_is_open
    assert state.try_close(ts_ns=60_999_999_999, bid=4251.0, ask=4251.2) is None
    result = state.try_close(ts_ns=61_000_000_000, bid=4251.0, ask=4251.2)
    assert result is not None
    assert result.execution_price == 4251.0
    assert result.gross_pnl_usd == pytest.approx(0.80)
    expected_commission = (4250.20 + 4251.0) * 25.0 / 1_000_000.0
    assert result.modeled_net_pnl_usd == pytest.approx(0.80 - expected_commission)
    assert not state.position_is_open


def test_fixed_horizon_rejects_overlapping_position() -> None:
    state = FixedHorizonExecutionState()
    state.open(entry())
    with pytest.raises(RuntimeError, match="already open"):
        state.open(entry())


def test_fixed_horizon_is_anchored_to_confirmed_fill() -> None:
    state = FixedHorizonExecutionState()
    signal = entry()
    filled = state.open_at_fill(
        signal,
        fill_ts_ns=3_000_000_000,
        fill_price=4250.35,
    )
    assert filled.entry_ts_ns == 3_000_000_000
    assert filled.execution_price == 4250.35
    assert filled.exit_due_ts_ns == 63_000_000_000
    assert state.try_close(ts_ns=62_999_999_999, bid=4251.0, ask=4251.2) is None
    assert state.try_close(ts_ns=63_000_000_000, bid=4251.0, ask=4251.2) is not None


def test_fill_cannot_precede_signal() -> None:
    state = FixedHorizonExecutionState()
    with pytest.raises(ValueError, match="precede"):
        state.open_at_fill(
            entry(),
            fill_ts_ns=999_999_999,
            fill_price=4250.35,
        )
    with pytest.raises(ValueError, match="finite"):
        state.open_at_fill(
            entry(),
            fill_ts_ns=1_000_000_000,
            fill_price=float("inf"),
        )


def test_fixed_horizon_closes_short_at_ask() -> None:
    state = FixedHorizonExecutionState()
    state.open(entry(-1))
    result = state.try_close(ts_ns=61_000_000_000, bid=4249.7, ask=4249.8)
    assert result is not None
    assert result.execution_price == 4249.8
    expected_commission = (4250.10 + 4249.8) * 25.0 / 1_000_000.0
    assert result.modeled_net_pnl_usd == pytest.approx(0.30 - expected_commission)
