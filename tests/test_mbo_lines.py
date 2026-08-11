import numpy as np

from gc_mbo.binary import CADENCE_DTYPE
from gc_mbo.dataset import NS_SECOND, PRICE_SCALE
from gc_mbo.mbo_lines import TICK_SIZE, arm_events, build_mbo_lines


def rows(count: int = 500) -> np.ndarray:
    value = np.zeros(count, dtype=CADENCE_DTYPE)
    value["ts"] = np.arange(count, dtype=np.uint64) * NS_SECOND
    value["symbol"] = 1
    value["book_valid"] = 1
    value["bid_px"] = int(3000 * PRICE_SCALE)
    value["ask_px"] = int((3000 + TICK_SIZE) * PRICE_SCALE)
    for level in ("1", "5", "10"):
        value[f"bid_size_{level}"] = 100
        value[f"ask_size_{level}"] = 100
    value["trade_buy"] = 1
    value["trade_notional"] = 3000 * PRICE_SCALE
    value["session_volume"] = np.arange(1, count + 1)
    value["session_notional"] = np.arange(1, count + 1) * 3000 * PRICE_SCALE
    return value


def test_lines_are_causal_under_future_mutation() -> None:
    original = rows()
    changed = original.copy()
    changed[420:]["bid_px"] += int(10 * PRICE_SCALE)
    changed[420:]["ask_px"] += int(10 * PRICE_SCALE)
    first = build_mbo_lines(original)
    second = build_mbo_lines(changed)
    for name in first.__dataclass_fields__:
        np.testing.assert_allclose(getattr(first, name)[:400], getattr(second, name)[:400])


def test_arm_event_fires_on_first_gap_threshold_crossing() -> None:
    value = rows()
    value["bid_px"][350:] -= int(0.3 * PRICE_SCALE)
    value["ask_px"][350:] -= int(0.3 * PRICE_SCALE)
    lines = build_mbo_lines(value)
    events = arm_events(value, lines, gap_ticks=2)
    assert events.tolist() == [350]
