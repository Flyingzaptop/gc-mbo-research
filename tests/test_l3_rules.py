from __future__ import annotations

import numpy as np

from gc_mbo.l3_rules import l3_feature_names, oriented_l3_summary


def test_l3_names_match_frozen_rust_width() -> None:
    names = l3_feature_names()
    assert len(names) == 266
    assert len(set(names)) == len(names)


def test_orientation_swaps_bid_and_ask() -> None:
    names = l3_feature_names()
    x = np.zeros((2, 266), dtype=np.float32)
    x[:, names.index("bid_age_l1_q50")] = 10
    x[:, names.index("ask_age_l1_q50")] = 3
    summary, output = oriented_l3_summary(x, np.array([1, -1]))
    support = output.index("support_age_l1_q50_s")
    resistance = output.index("resistance_age_l1_q50_s")
    np.testing.assert_array_equal(summary[:, support], [10, 3])
    np.testing.assert_array_equal(summary[:, resistance], [3, 10])

