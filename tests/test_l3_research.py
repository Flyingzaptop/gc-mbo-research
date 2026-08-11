import numpy as np
import polars as pl

from gc_mbo.binary import CADENCE_DTYPE
from gc_mbo.l3_research import dual_side_markouts, match_metadata_indices, path_diagnostics
from gc_mbo.l3_rules import ALIGNMENT_DTYPE


def test_match_metadata_indices_handles_duplicates_and_omissions():
    metadata = np.array([10, 10, 20, 30, 30], dtype=np.uint64)
    alignment = np.array([10, 10, 30, 30], dtype=np.uint64)
    assert match_metadata_indices(metadata, alignment).tolist() == [0, 1, 3, 4]


def test_path_diagnostics_uses_actual_side_and_round_trip_fee():
    rows = np.zeros(5, dtype=CADENCE_DTYPE)
    rows["ts"] = np.arange(1, 6, dtype=np.uint64) * 1_000_000_000
    rows["symbol"] = 1
    rows["book_valid"] = 1
    rows["bid_px"] = np.array([1000, 1010, 1020, 1030, 1040]) * 1_000_000_000
    rows["ask_px"] = rows["bid_px"] + 10 * 1_000_000_000
    metadata = pl.DataFrame({"signal_index": [0], "direction": [1]})
    alignment = np.zeros(1, dtype=ALIGNMENT_DTYPE)
    alignment["candidate_ts"] = 1_050_000_000
    alignment["event_ts"] = 1_100_000_000
    alignment["bid_px"] = 1000 * 1_000_000_000
    alignment["ask_px"] = 1010 * 1_000_000_000
    result = path_diagnostics(rows, metadata, alignment, horizons=(1, 2), barriers=((5, 20),))
    assert result["net_1s"][0] == -0.5
    assert result["net_2s"][0] == 9.5
    assert result["mfe_2s"][0] == 9.5
    assert result["mae_2s"][0] == -0.5
    assert result["barrier_reason_t5_s20"][0] == 1
    assert result["barrier_net_t5_s20"][0] == 19.5


def test_dual_side_markouts_are_side_correct():
    rows = np.zeros(4, dtype=CADENCE_DTYPE)
    rows["ts"] = np.arange(1, 5, dtype=np.uint64) * 1_000_000_000
    rows["symbol"] = 1
    rows["book_valid"] = 1
    rows["bid_px"] = np.array([1000, 1010, 1020, 1030]) * 1_000_000_000
    rows["ask_px"] = rows["bid_px"] + 1 * 1_000_000_000
    metadata = pl.DataFrame({"signal_index": [0]})
    alignment = np.zeros(1, dtype=ALIGNMENT_DTYPE)
    alignment["candidate_ts"] = 1_050_000_000
    alignment["event_ts"] = 1_100_000_000
    alignment["bid_px"] = 1000 * 1_000_000_000
    alignment["ask_px"] = 1001 * 1_000_000_000
    result = dual_side_markouts(rows, metadata, alignment, horizons=(1,))
    assert result["long_net_1s"][0] == 18.5
    assert result["short_net_1s"][0] == -21.5
