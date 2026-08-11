from __future__ import annotations

import numpy as np

from gc_mbo.execution_state import FixedHorizonExecutionState
from gc_mbo.minute_policy import EntryDecision
from gc_mbo.risk_gate import ShadowPerformanceGate
from gc_mbo.shadow_engine import ShadowTradingEngine


class _Policy:
    def __init__(self) -> None:
        self.calls = 0

    def try_entry(self, **kwargs):
        self.calls += 1
        if self.calls != 1:
            return None
        return EntryDecision(
            direction=1,
            execution_price=kwargs["ask"],
            score=0.2,
            episode_id=kwargs["episode_id"],
            entry_ts_ns=kwargs["ts_ns"],
            exit_due_ts_ns=kwargs["ts_ns"] + 60_000_000_000,
        )


def step(engine: ShadowTradingEngine, ts_ns: int, bid: float, ask: float):
    return engine.step(
        ts_ns=ts_ns,
        episode_id=1,
        direction=1,
        retrace_ticks=2.0,
        armed_wait_seconds=60.0,
        base_features=np.zeros(50, dtype=np.float32),
        cadence_sequence=np.zeros((120, 49), dtype=np.float32),
        bid=bid,
        ask=ask,
    )


def test_shadow_engine_opens_closes_and_updates_gate() -> None:
    engine = ShadowTradingEngine(
        _Policy(),  # type: ignore[arg-type]
        FixedHorizonExecutionState(),
        ShadowPerformanceGate(window=1),
    )
    opened = step(engine, 0, 4250.0, 4250.1)
    assert opened.entry is not None
    assert opened.exit is None
    assert not opened.live_entry_gate_open

    closed = step(engine, 60_000_000_000, 4251.0, 4251.1)
    assert closed.entry is None
    assert closed.exit is not None
    assert closed.exit.execution_price == 4251.0
    assert closed.trailing_shadow_pnl_usd > 0
    assert closed.shadow_observations == 1
    assert closed.live_entry_gate_open


def test_shadow_gate_respects_configurable_minimum() -> None:
    gate = ShadowPerformanceGate(
        window=2,
        minimum_trailing_pnl_usd=1.0,
    )
    gate.observe(0.6)
    gate.observe(0.5)
    assert gate.allows_live_entry
    gate.observe(-0.2)
    assert not gate.allows_live_entry


def test_stale_quote_skips_entry_and_due_exit_until_fresh_bbo() -> None:
    policy = _Policy()
    engine = ShadowTradingEngine(
        policy,  # type: ignore[arg-type]
        FixedHorizonExecutionState(),
        ShadowPerformanceGate(window=1),
        max_quote_age_ms=1,
    )
    stale = engine.step(
        ts_ns=2_000_000,
        episode_id=1,
        direction=1,
        retrace_ticks=2.0,
        armed_wait_seconds=60.0,
        base_features=np.zeros(50, dtype=np.float32),
        cadence_sequence=np.zeros((120, 49), dtype=np.float32),
        bid=4250.0,
        ask=4250.1,
        bid_ts_ns=0,
        ask_ts_ns=0,
    )
    assert not stale.quote_is_fresh
    assert stale.entry is None
    assert policy.calls == 0

    fresh = engine.step(
        ts_ns=60_000_000_000,
        episode_id=1,
        direction=1,
        retrace_ticks=2.0,
        armed_wait_seconds=60.0,
        base_features=np.zeros(50, dtype=np.float32),
        cadence_sequence=np.zeros((120, 49), dtype=np.float32),
        bid=4250.0,
        ask=4250.1,
        bid_ts_ns=60_000_000_000,
        ask_ts_ns=60_000_000_000,
    )
    assert fresh.quote_is_fresh
    assert fresh.entry is not None

    due_stale = engine.step(
        ts_ns=121_000_000_000,
        episode_id=2,
        direction=1,
        retrace_ticks=2.0,
        armed_wait_seconds=60.0,
        base_features=np.zeros(50, dtype=np.float32),
        cadence_sequence=np.zeros((120, 49), dtype=np.float32),
        bid=4251.0,
        ask=4251.1,
        bid_ts_ns=117_000_000_000,
        ask_ts_ns=117_000_000_000,
    )
    assert due_stale.exit is None
    assert engine.execution.position_is_open

    due_fresh = engine.step(
        ts_ns=121_000_000_000,
        episode_id=2,
        direction=1,
        retrace_ticks=2.0,
        armed_wait_seconds=60.0,
        base_features=np.zeros(50, dtype=np.float32),
        cadence_sequence=np.zeros((120, 49), dtype=np.float32),
        bid=4251.0,
        ask=4251.1,
        bid_ts_ns=121_000_000_000,
        ask_ts_ns=121_000_000_000,
    )
    assert due_fresh.exit is not None
    assert not engine.execution.position_is_open
