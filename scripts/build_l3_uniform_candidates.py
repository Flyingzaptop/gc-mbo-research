from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl
import zstandard as zstd

from gc_mbo.binary import load_cadence
from gc_mbo.rule_strategy import NS_SECOND, PRICE_SCALE, TICK_USD
from gc_mbo.sixth_cache import CANDIDATE_DTYPE, CANDIDATE_MAGIC
from gc_mbo.usd_poc import month_from_path


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "artifacts" / "features"
TRAIN_MONTHS = tuple(range(202510, 202513)) + tuple(range(202601, 202606))
LATENCY_NS = 50_000_000
PERIOD_SECONDS = 15


def segment_age(rows: np.ndarray) -> np.ndarray:
    continuous = (
        (np.diff(rows["ts"].astype(np.int64)) == NS_SECOND)
        & (rows["symbol"][1:] == rows["symbol"][:-1])
    )
    starts = np.flatnonzero(np.r_[True, ~continuous])
    ends = np.r_[starts[1:], len(rows)]
    age = np.empty(len(rows), dtype=np.int32)
    for start, end in zip(starts, ends):
        age[start:end] = np.arange(end - start, dtype=np.int32)
    return age


def write_candidates(path: Path, values: np.ndarray) -> None:
    with path.open("wb") as output:
        with zstd.ZstdCompressor(level=3).stream_writer(output, closefd=False) as writer:
            writer.write(CANDIDATE_MAGIC)
            writer.write(CANDIDATE_DTYPE.itemsize.to_bytes(4, "little"))
            writer.write((1).to_bytes(4, "little"))
            writer.write(values.tobytes())


def build_month(path: Path) -> tuple[Path, int]:
    month = month_from_path(path)
    rows = load_cadence(path)
    age = segment_age(rows)
    spread = (
        rows["ask_px"].astype(np.float64) - rows["bid_px"].astype(np.float64)
    ) / (PRICE_SCALE * TICK_USD)
    second = rows["ts"].astype(np.uint64) // np.uint64(NS_SECOND)
    mask = (
        (rows["book_valid"] == 1)
        & (rows["ask_px"] > rows["bid_px"])
        & (spread <= 8.0)
        & (age >= 300)
        & (second % PERIOD_SECONDS == 0)
    )
    index = np.flatnonzero(mask)
    metadata = pl.DataFrame(
        {
            "month": np.full(len(index), month, dtype=np.int32),
            "signal_index": index.astype(np.int64),
            "candidate_ts": (rows["ts"][index] + LATENCY_NS).astype(np.uint64),
        }
    )
    values = np.zeros(len(index), dtype=CANDIDATE_DTYPE)
    values["decision_ts"] = metadata["candidate_ts"].to_numpy()
    values["entry_ts"] = values["decision_ts"]
    values["exit_ts"] = values["decision_ts"]
    values["episode"] = np.arange(len(index), dtype=np.uint32)
    values["day"] = (values["decision_ts"] // np.uint64(86_400 * NS_SECOND)).astype(np.int32)
    values["direction"] = 1
    values["executed"] = 1
    values["bid"] = rows["bid_px"][index]
    values["ask"] = rows["ask_px"][index]
    candidate_path = FEATURES / f"l3_uniform_{month}.candidates.bin.zst"
    write_candidates(candidate_path, values)
    metadata.write_parquet(FEATURES / f"l3_uniform_{month}.metadata.parquet", compression="zstd")
    return candidate_path, len(index)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--month", type=int, action="append")
    args = parser.parse_args()
    months = tuple(args.month) if args.month else TRAIN_MONTHS
    for path in sorted(FEATURES.glob("*.cadence.bin.zst")):
        month = month_from_path(path)
        if month not in months:
            continue
        output, count = build_month(path)
        print(f"{month}: {count:,} -> {output.name}", flush=True)


if __name__ == "__main__":
    main()

