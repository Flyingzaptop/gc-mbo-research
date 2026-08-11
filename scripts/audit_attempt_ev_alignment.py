from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from audit_fifo_trap_v2 import feature_matrix
from gc_mbo.binary import load_cadence
from gc_mbo.fifo_horizon import load_fifo_horizon
from gc_mbo.l3_rules import load_alignment
from gc_mbo.usd_poc import month_from_path


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "artifacts" / "features"
OUT = ROOT / "artifacts" / "reports" / "attempt_ev_l2_v4"
MONTHS = [202510, 202511, 202512, 202601, 202602, 202603, 202604, 202605, 202606, 202607]
LATENCIES_MS = [50, 100, 250, 500]
SOURCE_FILES = [
    ROOT / "scripts" / "build_l3_uniform_candidates.py",
    ROOT / "scripts" / "build_l3_uniform_snapshots.py",
    ROOT / "scripts" / "audit_fifo_trap_v2.py",
    ROOT / "src" / "gc_mbo" / "binary.py",
    ROOT / "src" / "gc_mbo" / "rule_strategy.py",
    ROOT / "src" / "gc_mbo" / "l3_research.py",
    ROOT / "src" / "gc_mbo" / "l3_rules.py",
    ROOT / "src" / "gc_mbo" / "seventh_l3.py",
    ROOT / "rust" / "gc-mbo" / "src" / "bin" / "seventh_l3.rs",
    ROOT / "rust" / "gc-mbo" / "src" / "bin" / "fifo_horizon.rs",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cadence_path(month: int) -> Path:
    matches = [path for path in FEATURES.glob("*.cadence.bin.zst") if month_from_path(path) == month]
    if len(matches) != 1:
        raise RuntimeError(f"expected one cadence file for {month}, found {matches}")
    return matches[0]


def audit_month(month: int) -> dict[str, object]:
    frame = pl.read_parquet(FEATURES / f"l3_uniform_{month}.snapshots.parquet")
    alignment = load_alignment(FEATURES / f"l3_uniform_{month}.alignment.bin.zst")
    cadence = load_cadence(cadence_path(month))
    labels, _, _ = load_fifo_horizon(
        FEATURES / f"fifo_horizon_conservative_{month}.labels.bin.zst"
    )
    model_x, model_columns = feature_matrix(month)
    n = len(frame)
    index = frame["signal_index"].to_numpy()
    candidate_ts = frame["candidate_ts"].to_numpy()
    event_ts = frame["event_ts"].to_numpy()
    delay_ms = frame["alignment_delay_ms"].to_numpy()
    expected_delay = (event_ts.astype(np.int64) - candidate_ts.astype(np.int64)) / 1e6
    checks: dict[str, bool] = {
        "row_counts_match": n == len(alignment) == len(model_x),
        "month_column_exact": bool(np.all(frame["month"].to_numpy() == month)),
        "signal_indices_in_range": bool(np.all((index >= 0) & (index < len(cadence)))),
        "candidate_is_cadence_plus_50ms": bool(
            np.array_equal(candidate_ts, cadence["ts"][index] + np.uint64(50_000_000))
        ),
        "candidate_ts_matches_alignment": bool(np.array_equal(candidate_ts, alignment["candidate_ts"])),
        "event_ts_matches_alignment": bool(np.array_equal(event_ts, alignment["event_ts"])),
        "alignment_delay_exact": bool(np.allclose(delay_ms, expected_delay, atol=1e-9, rtol=0.0)),
        "alignment_is_nonnegative": bool(np.all(event_ts >= candidate_ts)),
        "alignment_within_1s": bool(np.all(event_ts - candidate_ts <= 1_000_000_000)),
        "entry_bid_matches_aligned_bbo": bool(
            np.allclose(frame["entry_bid"].to_numpy(), alignment["bid_px"] / 1e9, atol=1e-12)
        ),
        "entry_ask_matches_aligned_bbo": bool(
            np.allclose(frame["entry_ask"].to_numpy(), alignment["ask_px"] / 1e9, atol=1e-12)
        ),
        "all_model_features_finite": bool(np.isfinite(model_x).all()),
        "future_columns_excluded": not any(
            str(name).startswith(("available_", "long_net_", "short_net_")) for name in model_columns
        ),
        "timestamps_excluded_from_model": not any(
            name in set(model_columns.tolist())
            for name in ("month", "signal_index", "candidate_ts", "event_ts", "utc_day")
        ),
    }
    latency_rows: dict[str, object] = {}
    for latency_ms in LATENCIES_MS:
        rows = labels[labels["latency_ms"] == latency_ms]
        latency_checks = {
            "row_count": len(rows) == n,
            "sample_index_equals_feature_row": bool(
                np.array_equal(rows["sample_index"], np.arange(n, dtype=np.uint32))
            ),
            "signal_ts_equals_feature_event_ts": bool(np.array_equal(rows["signal_ts"], event_ts)),
            "arrival_ts_is_signal_plus_latency": bool(
                np.array_equal(rows["arrival_ts"], event_ts + latency_ms * 1_000_000)
            ),
            "instrument_ids_present_for_valid_entries": bool(
                np.all(rows["instrument_id"][rows["entry_valid"] == 1] > 0)
            ),
        }
        checks[f"labels_L{latency_ms}"] = all(latency_checks.values())
        latency_rows[str(latency_ms)] = latency_checks
    passed = all(checks.values())
    return {
        "month": month,
        "rows": n,
        "model_feature_count": int(model_x.shape[1]),
        "alignment_delay_ms_min": float(delay_ms.min()),
        "alignment_delay_ms_median": float(np.median(delay_ms)),
        "alignment_delay_ms_max": float(delay_ms.max()),
        "checks": checks,
        "latencies": latency_rows,
        "pass": passed,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    months = [audit_month(month) for month in MONTHS]
    source_manifest = {
        str(path.relative_to(ROOT)).replace("\\", "/"): {
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in SOURCE_FILES
    }
    report = {
        "pass": all(item["pass"] for item in months),
        "months": months,
        "causal_source_review": {
            "cadence_features": "Trailing rolling windows at the cadence row; candidate_ts is exactly cadence ts + 50 ms.",
            "l3_snapshot": "Rust emits features immediately after the complete F_LAST event at event_ts; labels use that same event_ts as signal_ts.",
            "refill_unrestored": "A trade contributes to lag L only when trade_ts + L <= feature_ts; partially observed future refill windows are excluded.",
            "alignment_delay_ms": "Known at the decision event and equals (event_ts - candidate_ts)/1e6; it contains no post-decision observation.",
            "label_start": "FIFO simulation starts at arrival_ts = event_ts + configured latency.",
        },
        "source_manifest": source_manifest,
    }
    (OUT / "alignment_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(
        [
            {
                "month": item["month"],
                "rows": item["rows"],
                "features": item["model_feature_count"],
                "delay_min_ms": item["alignment_delay_ms_min"],
                "delay_median_ms": item["alignment_delay_ms_median"],
                "delay_max_ms": item["alignment_delay_ms_max"],
                "pass": item["pass"],
            }
            for item in months
        ]
    ).to_csv(OUT / "alignment_audit_summary.csv", index=False)
    if not report["pass"]:
        raise RuntimeError("alignment audit failed")
    print(f"alignment audit PASS: {sum(item['rows'] for item in months):,} rows")


if __name__ == "__main__":
    main()
