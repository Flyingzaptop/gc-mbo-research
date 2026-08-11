from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trades", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=int, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.seconds <= 0:
        raise ValueError("seconds must be positive")
    frame = pl.read_parquet(args.trades).sort("entry_ts").with_columns(
        (pl.col("entry_ts") + args.seconds * 1_000_000_000).alias("exit_ts"),
        pl.lit(args.seconds).alias("hold_seconds"),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(args.output)
    print(f"wrote={args.output} trades={frame.height} horizon_seconds={args.seconds}")


if __name__ == "__main__":
    main()
