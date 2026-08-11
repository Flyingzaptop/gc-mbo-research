from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from gc_mbo.binary import load_cadence
from gc_mbo.l3_research import build_snapshot_frame, match_metadata_indices
from gc_mbo.l3_rules import load_alignment
from gc_mbo.seventh_l3 import load_l3
from gc_mbo.usd_poc import month_from_path


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "artifacts" / "features"
REPORTS = ROOT / "artifacts" / "reports" / "mbo_rule_discovery"
TRAIN_MONTHS = tuple(range(202510, 202513)) + tuple(range(202601, 202606))


def cadence_path(month: int) -> Path:
    matches = [path for path in FEATURES.glob("*.cadence.bin.zst") if month_from_path(path) == month]
    if len(matches) != 1:
        raise ValueError(f"expected one cadence file for {month}, got {len(matches)}")
    return matches[0]


def build_month(month: int) -> tuple[Path, dict[str, int | float]]:
    metadata = pl.read_parquet(FEATURES / f"l3_rules_{month}.metadata.parquet")
    alignment = load_alignment(FEATURES / f"l3_rules_{month}.alignment.bin.zst")
    l3 = load_l3(FEATURES / f"l3_rules_{month}.l3.bin.zst")
    indices = match_metadata_indices(
        metadata["candidate_ts"].to_numpy(), alignment["candidate_ts"]
    )
    matched = metadata[indices]
    rows = load_cadence(cadence_path(month))
    frame = build_snapshot_frame(rows, matched, alignment, l3)
    output = FEATURES / f"l3_rules_{month}.snapshots.parquet"
    frame.write_parquet(output, compression="zstd")
    stats: dict[str, int | float] = {
        "month": month,
        "candidates": metadata.height,
        "matched": matched.height,
        "omitted": metadata.height - matched.height,
        "matched_pct": 100.0 * matched.height / metadata.height,
        "available_3600s": int(frame["available_3600s"].sum()),
    }
    return output, stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--month", type=int, action="append")
    args = parser.parse_args()
    months = tuple(args.month) if args.month else TRAIN_MONTHS
    REPORTS.mkdir(parents=True, exist_ok=True)
    all_stats = []
    for month in months:
        output, stats = build_month(month)
        all_stats.append(stats)
        print(f"{month}: {stats['matched']:,} rows -> {output.name}", flush=True)
    (REPORTS / "l3_snapshot_build.json").write_text(
        json.dumps(all_stats, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()

