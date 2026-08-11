import numpy as np

from gc_mbo.binary import CADENCE_DTYPE, EVENT_DTYPE
from gc_mbo.dataset import cadence_features, event_features


def test_feature_shapes_and_finiteness():
    events = np.zeros(3, dtype=EVENT_DTYPE)
    events["effective_ts"] = [1, 2, 3]
    events["bid_px"] = 3_000_000_000_000
    events["ask_px"] = 3_000_100_000_000
    events["bid_size"] = 10
    events["ask_size"] = 12
    events["price"] = 3_000_000_000_000
    events["size"] = 1
    events["action"] = ord("A")
    events["side"] = ord("B")
    ef = event_features(events, 1_000_000_000)
    assert ef.shape == (3, 30)
    assert np.isfinite(ef).all()

    cadence = np.zeros(120, dtype=CADENCE_DTYPE)
    cadence["ts"] = np.arange(120) * 1_000_000_000
    cadence["bid_px"] = 3_000_000_000_000
    cadence["ask_px"] = 3_000_100_000_000
    for suffix in ("1", "5", "10"):
        cadence[f"bid_size_{suffix}"] = 10
        cadence[f"ask_size_{suffix}"] = 12
        cadence[f"bid_count_{suffix}"] = 4
        cadence[f"ask_count_{suffix}"] = 5
    cf = cadence_features(cadence)
    assert cf.shape == (120, 49)
    assert np.isfinite(cf).all()


def test_cadence_features_are_prefix_invariant() -> None:
    rng = np.random.default_rng(7)
    cadence = np.zeros(180, dtype=CADENCE_DTYPE)
    cadence["ts"] = np.arange(180) * 1_000_000_000
    mid = 3_000_000_000_000 + np.cumsum(rng.integers(-2, 3, size=180)) * 100_000_000
    cadence["bid_px"] = mid - 50_000_000
    cadence["ask_px"] = mid + 50_000_000
    for suffix in ("1", "5", "10"):
        cadence[f"bid_size_{suffix}"] = rng.integers(1, 50, size=180)
        cadence[f"ask_size_{suffix}"] = rng.integers(1, 50, size=180)
        cadence[f"bid_count_{suffix}"] = rng.integers(1, 10, size=180)
        cadence[f"ask_count_{suffix}"] = rng.integers(1, 10, size=180)
    for name in (
        "add_bid",
        "add_ask",
        "cancel_bid",
        "cancel_ask",
        "modify_bid_delta",
        "modify_ask_delta",
        "trade_buy",
        "trade_sell",
        "count_add",
        "count_cancel",
        "count_modify",
        "count_trade",
        "count_fill",
        "count_all",
    ):
        cadence[name] = rng.integers(0, 25, size=180)
    cadence["trade_notional"] = (
        cadence["trade_buy"].astype(np.float64)
        + cadence["trade_sell"].astype(np.float64)
    ) * mid
    cadence["session_volume"] = np.cumsum(
        cadence["trade_buy"] + cadence["trade_sell"], dtype=np.uint64
    )
    cadence["session_notional"] = np.cumsum(
        cadence["trade_notional"], dtype=np.float64
    )

    full = cadence_features(cadence)
    for stop in (61, 90, 121, 179):
        prefix = cadence_features(cadence[:stop])
        np.testing.assert_allclose(prefix, full[:stop], rtol=0, atol=1e-6)
