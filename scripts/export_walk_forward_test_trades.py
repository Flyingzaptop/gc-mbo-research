from __future__ import annotations

import os
from pathlib import Path

import polars as pl


ROOT = Path(__file__).resolve().parents[1]
MODEL = Path(
    os.environ.get(
        "WALK_FORWARD_OUTPUT",
        ROOT / "artifacts/models/walk_forward_consensus_v1",
    )
)
OUTPUT = MODEL / "test_selected_trades.parquet"
MONTHS = (202602, 202604, 202606)


def main() -> None:
    frames = []
    for month in MONTHS:
        frame = (
            pl.read_parquet(MODEL / f"test_{month}/selected_trades.parquet")
            .filter(pl.col("split") == "test")
            .with_columns(pl.lit(f"test_{month}").alias("split"))
        )
        frames.append(frame)
    result = pl.concat(frames).sort("entry_ts")
    result.write_parquet(OUTPUT)
    print(f"wrote={OUTPUT} trades={result.height}")


if __name__ == "__main__":
    main()
