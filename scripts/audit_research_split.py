from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "artifacts/cache/context_lstm"
OUTPUT = ROOT / "artifacts/reports/research_split_audit.json"
TRAIN_MONTHS = tuple(range(202510, 202513)) + tuple(range(202601, 202606))
VALIDATION_MONTH = 202606
TEST_MONTH = 202607
LSTM_DIRS = [
    ROOT / "artifacts/models/minute_boundary_lstm_v1",
    *[
        ROOT / f"artifacts/models/minute_boundary_lstm_seed{seed}"
        for seed in range(43, 50)
    ],
]


def iso(ns: int) -> str:
    return str(np.datetime64(int(ns), "ns"))


def main() -> None:
    cached_months = sorted(int(path.stem) for path in CACHE.glob("*.npz"))
    month_ranges = {}
    train_samples = 0
    for month in cached_months:
        with np.load(CACHE / f"{month}.npz") as archive:
            ts = archive["ts"]
            pnl = archive["pnl"]
            month_ranges[str(month)] = {
                "samples": int(len(ts)),
                "first_decision_ts": iso(ts.min()),
                "last_decision_ts": iso(ts.max()),
            }
            if month in TRAIN_MONTHS:
                train_samples += int(np.isfinite(pnl).sum())

    lstm_metrics = [
        json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
        for directory in LSTM_DIRS
    ]
    current = pl.read_parquet(
        ROOT / "artifacts/models/lstm_seed_sweep_consensus/votes_8_trades.parquet"
    ).sort("entry_ts")
    split_ranges = {}
    for split in current["split"].unique().sort().to_list():
        part = current.filter(pl.col("split") == split)
        split_ranges[split] = {
            "trades": part.height,
            "first_entry_ts": iso(part["entry_ts"].min()),
            "last_entry_ts": iso(part["entry_ts"].max()),
            "net_pnl_usd": float(part["ctrader_net_pnl_usd"].sum()),
        }

    expected_cache = [*TRAIN_MONTHS, VALIDATION_MONTH, TEST_MONTH]
    july = current.filter(pl.col("split") == "july")
    checks = {
        "cache_months_are_october_through_july": cached_months == expected_cache,
        "all_8_lstm_train_sample_counts_match_october_through_may": all(
            int(metrics["train_samples"]) == train_samples
            for metrics in lstm_metrics
        ),
        "xgb_declares_october_through_may_training": json.loads(
            (
                ROOT / "artifacts/models/minute_boundary_xgb_v4/metrics.json"
            ).read_text(encoding="utf-8")
        )["training_months"]
        == "2025-10 through 2026-05",
        "current_exact_rows_are_june_validation_or_july_test": set(
            current["split"].unique().to_list()
        )
        == {"june_calibration", "june_confirmation", "july"},
        "july_rows_are_strictly_in_july": bool(
            july.select(
                (
                    (pl.from_epoch("entry_ts", time_unit="ns").dt.year() == 2026)
                    & (pl.from_epoch("entry_ts", time_unit="ns").dt.month() == 7)
                ).all()
            ).item()
        ),
    }
    report = {
        "requested_split": {
            "train": "2025-10 through 2026-05",
            "validation": "2026-06 (first 15 UTC days calibration; remainder confirmation)",
            "test": "available 2026-07 data",
        },
        "cache_month_ranges": month_ranges,
        "expected_lstm_train_samples": train_samples,
        "current_v2_exact_split_ranges": split_ranges,
        "expanding_walk_forward_folds": [
            {"train_through": 202512, "validation": 202601, "test": 202602},
            {"train_through": 202602, "validation": 202603, "test": 202604},
            {"train_through": 202604, "validation": 202605, "test": 202606},
        ],
        "selection_warning": (
            "The July rows were test data for base models, but the 8/8 vote level "
            "and wait120 comparison were inspected after seeing June/July. They are "
            "post-hoc shadow candidates, not untouched prospective tests."
        ),
        "checks": checks,
        "all_checks_passed": all(checks.values()),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["all_checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
