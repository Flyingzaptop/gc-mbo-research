import numpy as np

from gc_mbo.seventh_l3 import orphan_quarantine


def test_orphan_quarantine_is_forward_causal_two_seconds():
    ts = np.asarray([99, 100, 101, 2_000_000_100, 2_000_000_101], dtype=np.uint64)
    audit = {"adjudication": [{"classification": "true_orphan", "ts": 100}]}
    assert orphan_quarantine(ts, audit).tolist() == [False, True, True, True, False]


def test_resolved_fill_does_not_quarantine():
    ts = np.asarray([100, 200], dtype=np.uint64)
    audit = {"adjudication": [{"classification": "resolved_tombstone", "ts": 100}]}
    assert not orphan_quarantine(ts, audit).any()
