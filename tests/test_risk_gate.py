import pytest

from gc_mbo.risk_gate import ShadowPerformanceGate


def test_shadow_gate_requires_full_profitable_window_and_recovers() -> None:
    gate = ShadowPerformanceGate(window=3)
    gate.observe(2.0)
    gate.observe(2.0)
    assert not gate.allows_live_entry
    gate.observe(-5.0)
    assert gate.trailing_pnl_usd == pytest.approx(-1.0)
    assert not gate.allows_live_entry
    gate.observe(4.0)
    assert gate.trailing_pnl_usd == pytest.approx(1.0)
    assert gate.allows_live_entry


def test_shadow_gate_rejects_invalid_window() -> None:
    with pytest.raises(ValueError, match="positive"):
        ShadowPerformanceGate(window=0)
