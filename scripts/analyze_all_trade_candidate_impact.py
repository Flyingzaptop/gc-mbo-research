from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from gc_mbo.vwap_entry import (
    ALL_TRADE_VWAP,
    SIDE_RESOLVED_VWAP,
    build_candidates,
)


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "artifacts/features"
OUTPUT = ROOT / "artifacts/reports/all_trade_candidate_impact.json"
RELEASE_TRADES = (
    ROOT / "artifacts/models/lstm_seed_sweep_consensus/votes_8_trades.parquet",
    ROOT / "artifacts/models/wait120_vote8_v1/current_exact_trades.parquet",
)


def keys(ts: np.ndarray, direction: np.ndarray) -> set[tuple[int, int]]:
    return set(zip(ts.astype(np.int64), direction.astype(np.int8), strict=True))


def main() -> None:
    release_keys: set[tuple[int, int]] = set()
    for path in RELEASE_TRADES:
        frame = pl.read_parquet(path, columns=["entry_ts", "direction"])
        release_keys |= keys(frame["entry_ts"].to_numpy(), frame["direction"].to_numpy())

    months = []
    all_side_keys: set[tuple[int, int]] = set()
    all_corrected_keys: set[tuple[int, int]] = set()
    for month in (202606, 202607):
        path = next(FEATURES.glob(f"*{str(month)[:4]}{str(month)[4:]}01-*.cadence.bin.zst"))
        side = build_candidates(path, month, feature_semantics=SIDE_RESOLVED_VWAP)
        corrected = build_candidates(path, month, feature_semantics=ALL_TRADE_VWAP)
        side_keys = keys(side.ts, side.direction)
        corrected_keys = keys(corrected.ts, corrected.direction)
        overlap = side_keys & corrected_keys
        all_side_keys |= side_keys
        all_corrected_keys |= corrected_keys
        months.append(
            {
                "month": month,
                "side_resolved_candidate_rows": len(side_keys),
                "all_trade_candidate_rows": len(corrected_keys),
                "overlap_rows": len(overlap),
                "side_resolved_only_rows": len(side_keys - corrected_keys),
                "all_trade_only_rows": len(corrected_keys - side_keys),
                "jaccard": len(overlap) / len(side_keys | corrected_keys),
                "side_resolved_episodes": int(np.unique(side.episode).size),
                "all_trade_episodes": int(np.unique(corrected.episode).size),
            }
        )
        print(json.dumps(months[-1]), flush=True)

    release_in_side = release_keys & all_side_keys
    release_in_corrected = release_keys & all_corrected_keys
    report = {
        "feature_versions": {
            "frozen": SIDE_RESOLVED_VWAP,
            "corrected": ALL_TRADE_VWAP,
        },
        "months": months,
        "release_entry_keys": len(release_keys),
        "release_entries_present_in_frozen_candidates": len(release_in_side),
        "release_entries_present_in_all_trade_candidates": len(release_in_corrected),
        "release_entries_lost_by_all_trade_semantics": sorted(
            {f"{ts}:{direction}" for ts, direction in release_keys - all_corrected_keys}
        ),
        "decision": (
            "Candidate topology changes under all-trade VWAP. Retrain every model "
            "and repeat walk-forward; never reuse frozen scores or thresholds."
        ),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
