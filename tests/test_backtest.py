import polars as pl
import pytest

from gc_mbo.backtest import keep_non_overlapping_positions


def test_keep_non_overlapping_positions_prefers_first_signal() -> None:
    frame = pl.DataFrame(
        {
            "entry_ts": [60, 0, 120, 241],
            "exit_ts": [180, 120, 240, 300],
            "signal": ["overlap", "first", "at_exit", "last"],
        }
    )
    result = keep_non_overlapping_positions(frame)
    assert result["signal"].to_list() == ["first", "at_exit", "last"]


def test_keep_non_overlapping_positions_rejects_invalid_duration() -> None:
    frame = pl.DataFrame({"entry_ts": [10], "exit_ts": [10]})
    with pytest.raises(ValueError, match="exit must be after entry"):
        keep_non_overlapping_positions(frame)
