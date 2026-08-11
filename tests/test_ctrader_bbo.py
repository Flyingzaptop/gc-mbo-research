from types import SimpleNamespace

import numpy as np

from scripts.download_ctrader_bbo import decode_ticks


def test_decode_ticks_applies_negative_relative_timestamps():
    ticks = [
        SimpleNamespace(timestamp=10_000, tick=100_000_000),
        SimpleNamespace(timestamp=-1_000, tick=10_000),
        SimpleNamespace(timestamp=-2_000, tick=10_000),
    ]
    timestamps, prices = decode_ticks(ticks, digits=2)
    np.testing.assert_array_equal(timestamps, [7_000, 9_000, 10_000])
    np.testing.assert_allclose(prices, [1000.20, 1000.10, 1000.00])
