from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from walk_forward_consensus import stats


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/reports/direction_placebo.json"
RATE = 25.0
SOURCES = {
    "v2_current": ROOT
    / "artifacts/models/lstm_seed_sweep_consensus/votes_8_trades.parquet",
    "v2_expanding_walk_forward": ROOT
    / "artifacts/models/walk_forward_lstm_seed_sweep_v1/vote8_exact_trades.parquet",
    "v3_current_wait120": ROOT
    / "artifacts/models/wait120_vote8_v1/current_exact_trades.parquet",
    "v3_expanding_walk_forward_wait120": ROOT
    / "artifacts/models/wait120_vote8_v1/walk_forward_exact_trades.parquet",
}


def reverse_short_pnl(frame: pl.DataFrame) -> np.ndarray:
    entry = frame["ctrader_entry_bid"].to_numpy().astype(float)
    exit_ = frame["ctrader_exit_ask"].to_numpy().astype(float)
    gross = -(exit_ - entry)
    commission = (entry + exit_) * RATE / 1_000_000.0
    return gross - commission


def summarize(frame: pl.DataFrame) -> dict:
    actual = frame["ctrader_net_pnl_usd"].to_numpy().astype(float)
    reverse = reverse_short_pnl(frame)
    result = {
        "same_timestamps_actual_long": stats(actual),
        "same_timestamps_reverse_short": stats(reverse),
        "long_minus_reverse_pnl_usd": float(actual.sum() - reverse.sum()),
    }
    if "split" in frame.columns:
        result["splits"] = {}
        for split in frame["split"].unique().sort().to_list():
            part = frame.filter(pl.col("split") == split)
            result["splits"][split] = {
                "actual_long": stats(
                    part["ctrader_net_pnl_usd"].to_numpy().astype(float)
                ),
                "reverse_short": stats(reverse_short_pnl(part)),
            }
    return result


def main() -> None:
    report = {
        "method": (
            "Frozen long entry timestamps. Placebo reverses only direction: short "
            "enters at saved cTrader BID and exits at saved ASK, with exact $25/$1m/side commission."
        ),
        "datasets": {
            name: summarize(pl.read_parquet(path).sort("entry_ts"))
            for name, path in SOURCES.items()
        },
        "interpretation": (
            "A negative reverse result on the identical timestamps supports the sign "
            "of the selected directional signal; it does not prove prospective edge."
        ),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
