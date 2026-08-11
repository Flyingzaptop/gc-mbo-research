from __future__ import annotations

from pathlib import Path

import polars as pl


ROOT = Path(__file__).resolve().parents[1]
POLICIES = {
    "long_only_xgb_v1": ROOT / "artifacts/models/long_only_xgb_v1/selected_trades.parquet",
    "high_confidence_v1": ROOT / "artifacts/models/high_confidence_v1/selected_trades.parquet",
}


def main() -> None:
    for name, path in POLICIES.items():
        frame = pl.read_parquet(path).with_columns(
            (pl.col("entry_ts") + 60_000_000_000).alias("exit_ts")
        )
        output = ROOT / "artifacts/models" / name / "selected_trades_60s.parquet"
        frame.write_parquet(output)
        print(f"{name}: {frame.height} -> {output}")


if __name__ == "__main__":
    main()
