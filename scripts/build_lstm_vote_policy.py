from __future__ import annotations

from pathlib import Path

import polars as pl


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "artifacts/models"
OUTPUT = MODELS / "lstm_vote2_xgb_v1"
KEYS = ["entry_ts", "exit_ts", "direction"]
LSTM_DIRS = (
    MODELS / "minute_boundary_lstm_v1",
    MODELS / "minute_boundary_lstm_seed43",
    MODELS / "minute_boundary_lstm_seed44",
)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    votes = []
    for seed, directory in enumerate(LSTM_DIRS):
        selected = pl.concat(
            [
                pl.read_parquet(directory / "june_selected_trades.parquet"),
                pl.read_parquet(directory / "july_selected_trades.parquet"),
            ]
        ).select(KEYS).unique()
        votes.append(selected.with_columns(pl.lit(seed).alias("seed")))
    vote_count = (
        pl.concat(votes)
        .group_by(KEYS)
        .agg(pl.col("seed").n_unique().alias("lstm_votes"))
        .filter(pl.col("lstm_votes") >= 2)
    )
    xgb = pl.read_parquet(
        MODELS / "minute_boundary_xgb_v4/final_policy/ctrader_trades.parquet"
    )
    selected = xgb.join(vote_count, on=KEYS).sort("entry_ts")
    selected_60s = selected.select(
        [
            column
            for column in selected.columns
            if not column.startswith("ctrader_") and not column.endswith("_age_ms")
        ]
    ).with_columns((pl.col("entry_ts") + 60_000_000_000).alias("exit_ts"))
    selected_60s.write_parquet(OUTPUT / "selected_trades_60s.parquet")
    print(f"selected {selected_60s.height} trades")


if __name__ == "__main__":
    main()
