import numpy as np

from scripts.evaluate_ctrader_trades import target_times_ms


def test_target_times_support_asymmetric_latency() -> None:
    result = target_times_ms(
        np.array([1_000_000_000, 3_000_000_000]),
        np.array([2_000_000_000, 4_000_000_000]),
        entry_latency_ms=500,
        exit_latency_ms=100,
    )
    np.testing.assert_array_equal(result, [1500, 2100, 3500, 4100])
