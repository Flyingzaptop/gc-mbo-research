from types import SimpleNamespace

import numpy as np

from analyze_consensus_persistence import NS_MINUTE, select


def sample() -> SimpleNamespace:
    return SimpleNamespace(
        direction=np.ones(7, dtype=np.int8),
        wait=np.array([30, 90, 150, 30, 90, 150, 210], dtype=float),
        episode=np.array([1, 1, 1, 2, 2, 2, 2], dtype=np.int64),
        ts=np.arange(7, dtype=np.int64) * NS_MINUTE,
    )


def test_persistence_waits_for_consecutive_approvals_and_uses_one_entry_per_episode():
    data = sample()
    approved = np.ones(7, dtype=bool)
    chosen = select(data, approved, persistence=2, wait_floor=30)
    assert chosen.tolist() == [1, 4]


def test_future_approval_change_cannot_move_an_existing_entry_backwards():
    data = sample()
    approved = np.array([True, True, False, True, True, False, False])
    before = select(data, approved, persistence=2, wait_floor=30)
    approved[5:] = True
    after = select(data, approved, persistence=2, wait_floor=30)
    assert before.tolist() == [1, 4]
    assert after[:2].tolist() == before.tolist()
