from __future__ import annotations

import polars as pl


def keep_non_overlapping_positions(
    frame: pl.DataFrame,
    *,
    entry_column: str = "entry_ts",
    exit_column: str = "exit_ts",
) -> pl.DataFrame:
    """Greedily keep chronological trades while at most one position is open."""
    ordered = frame.sort(entry_column)
    if ordered.is_empty():
        return ordered

    keep: list[int] = []
    position_exit = -1
    entries = ordered[entry_column].to_list()
    exits = ordered[exit_column].to_list()
    for index, (entry_ts, exit_ts) in enumerate(zip(entries, exits)):
        if exit_ts <= entry_ts:
            raise ValueError("trade exit must be after entry")
        if entry_ts >= position_exit:
            keep.append(index)
            position_exit = exit_ts
    return ordered[keep]
