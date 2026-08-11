from __future__ import annotations

import numpy as np

from gc_mbo.binary import CADENCE_DTYPE
from gc_mbo.rule_strategy import (
    PRICE_SCALE,
    build_rule_state,
    onset_direction,
    persistent_direction,
    rolling_sum,
)


def test_rolling_sum_is_causal() -> None:
    values = np.array([1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(rolling_sum(values, 2), [1.0, 3.0, 5.0, 7.0])


def test_persistent_direction_requires_consecutive_equal_sign() -> None:
    direction = np.array([0, 1, 1, -1, -1, -1, 0], dtype=np.int8)
    np.testing.assert_array_equal(
        persistent_direction(direction, 2),
        np.array([0, 0, 1, 0, -1, -1, 0], dtype=np.int8),
    )


def test_onset_direction_emits_only_state_changes() -> None:
    direction = np.array([0, 1, 1, 1, 0, -1, -1, 1], dtype=np.int8)
    np.testing.assert_array_equal(
        onset_direction(direction),
        np.array([0, 1, 0, 0, 0, -1, 0, 1], dtype=np.int8),
    )


def test_state_invalidates_warmup_after_gap() -> None:
    rows = np.zeros(12, dtype=CADENCE_DTYPE)
    rows["ts"] = np.array([*range(6), *range(20, 26)], dtype=np.uint64) * 1_000_000_000
    rows["symbol"] = 1
    rows["book_valid"] = 1
    rows["bid_px"] = int(2_000 * PRICE_SCALE)
    rows["ask_px"] = int(2_000.1 * PRICE_SCALE)
    rows["bid_size_1"] = rows["ask_size_1"] = 10
    rows["bid_size_5"] = rows["ask_size_5"] = 20
    rows["bid_size_10"] = rows["ask_size_10"] = 30
    state = build_rule_state(rows, warmup=2)
    np.testing.assert_array_equal(
        state.valid,
        [False, False, True, True, True, True, False, False, True, True, True, True],
    )
