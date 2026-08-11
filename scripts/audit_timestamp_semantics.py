from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from gc_mbo.binary import (
    CADENCE_DTYPE,
    EVENT_DTYPE,
    MAGIC_CADENCE,
    MAGIC_EVENT,
    iter_zstd_records,
)


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "artifacts/features"
OUTPUT = ROOT / "artifacts/reports/timestamp_semantics.json"
NS_SECOND = 1_000_000_000
RELEASE_TRADES = (
    ROOT / "artifacts/models/high_confidence_v1/exit_60s/ctrader_trades.parquet",
    ROOT / "artifacts/models/lstm_seed_sweep_consensus/votes_8_trades.parquet",
    ROOT / "artifacts/models/walk_forward_lstm_seed_sweep_v1/vote8_exact_trades.parquet",
    ROOT / "artifacts/models/wait120_vote8_v1/current_exact_trades.parquet",
    ROOT / "artifacts/models/wait120_vote8_v1/walk_forward_exact_trades.parquet",
)


def main() -> None:
    files = sorted(FEATURES.glob("*.events.bin.zst"))
    rows = []
    totals = {
        "events": 0,
        "snapshot_events": 0,
        "normal_events": 0,
        "normal_monotonic_clamps": 0,
        "normal_clamps_crossing_second": 0,
        "snapshot_effective_not_ts_recv": 0,
        "effective_timeline_regressions": 0,
        "maybe_bad_book_events": 0,
        "maybe_bad_book_rows_marked_valid": 0,
        "trade_events": 0,
        "trade_side_bid": 0,
        "trade_side_ask": 0,
        "trade_side_none": 0,
        "trade_side_other": 0,
    }
    max_clamp_ns = 0
    snapshot_deltas = []
    cross_second_events = []
    maybe_bad_days: dict[int, int] = {}
    for path in files:
        counts = {key: 0 for key in totals}
        file_max_clamp = 0
        previous_effective: int | None = None
        for chunk in iter_zstd_records(path, EVENT_DTYPE, MAGIC_EVENT):
            effective = chunk["effective_ts"].astype(np.int64)
            event = chunk["ts_event"].astype(np.int64)
            received = chunk["ts_recv"].astype(np.int64)
            snapshot = chunk["is_snapshot"] == 1
            normal = ~snapshot
            maybe_bad = (chunk["flags"] & 4) != 0
            trade = chunk["action"] == ord("T")
            clamp = effective[normal] - event[normal]
            clamped = clamp > 0
            counts["events"] += len(chunk)
            counts["snapshot_events"] += int(snapshot.sum())
            counts["normal_events"] += int(normal.sum())
            counts["maybe_bad_book_events"] += int(maybe_bad.sum())
            counts["maybe_bad_book_rows_marked_valid"] += int(
                (maybe_bad & (chunk["book_valid"] == 1)).sum()
            )
            counts["trade_events"] += int(trade.sum())
            counts["trade_side_bid"] += int(
                (trade & (chunk["side"] == ord("B"))).sum()
            )
            counts["trade_side_ask"] += int(
                (trade & (chunk["side"] == ord("A"))).sum()
            )
            counts["trade_side_none"] += int(
                (trade & (chunk["side"] == ord("N"))).sum()
            )
            counts["trade_side_other"] += int(
                (
                    trade
                    & ~np.isin(
                        chunk["side"],
                        np.asarray([ord("A"), ord("B"), ord("N")], dtype=np.uint8),
                    )
                ).sum()
            )
            for day, count in zip(
                *np.unique(effective[maybe_bad] // (86_400 * NS_SECOND), return_counts=True)
            ):
                maybe_bad_days[int(day)] = maybe_bad_days.get(int(day), 0) + int(count)
            counts["normal_monotonic_clamps"] += int(clamped.sum())
            counts["normal_clamps_crossing_second"] += int(
                (
                    effective[normal][clamped] // NS_SECOND
                    != event[normal][clamped] // NS_SECOND
                ).sum()
            )
            cross = normal & (effective // NS_SECOND != event // NS_SECOND)
            for index in np.flatnonzero(cross):
                cross_second_events.append(
                    {
                        "file": path.name,
                        "ts_event_ns": int(event[index]),
                        "effective_ts_ns": int(effective[index]),
                        "delay_ns": int(effective[index] - event[index]),
                        "action": chr(int(chunk["action"][index])),
                    }
                )
            counts["snapshot_effective_not_ts_recv"] += int(
                (effective[snapshot] != received[snapshot]).sum()
            )
            if previous_effective is not None and len(effective):
                counts["effective_timeline_regressions"] += int(
                    effective[0] < previous_effective
                )
            if len(effective) > 1:
                counts["effective_timeline_regressions"] += int(
                    (np.diff(effective) < 0).sum()
                )
            if len(effective):
                previous_effective = int(effective[-1])
            if len(clamp):
                file_max_clamp = max(file_max_clamp, int(clamp.max()))
            if snapshot.any():
                snapshot_deltas.extend(
                    (received[snapshot] - event[snapshot]).astype(np.int64).tolist()
                )
        for key, value in counts.items():
            totals[key] += value
        max_clamp_ns = max(max_clamp_ns, file_max_clamp)
        rows.append(
            {
                "file": path.name,
                **counts,
                "max_normal_monotonic_clamp_ns": file_max_clamp,
            }
        )
        print(f"audited={len(rows)}/{len(files)} file={path.name}", flush=True)

    cadence_rows = 0
    cadence_invalid_rows = 0
    for path in sorted(FEATURES.glob("*.cadence.bin.zst")):
        for chunk in iter_zstd_records(path, CADENCE_DTYPE, MAGIC_CADENCE):
            cadence_rows += len(chunk)
            cadence_invalid_rows += int((chunk["book_valid"] != 1).sum())

    snapshot_delta = np.asarray(snapshot_deltas, dtype=np.int64)
    release = pl.concat(
        [pl.read_parquet(path, columns=["entry_ts", "exit_ts"]) for path in RELEASE_TRADES]
    ).unique().sort("entry_ts")
    release_entry = release["entry_ts"].to_numpy().astype(np.int64)
    release_exit = release["exit_ts"].to_numpy().astype(np.int64)
    release_context_overlap = 0
    for row in cross_second_events:
        ts = row["ts_event_ns"]
        overlaps = (release_entry - 120 * NS_SECOND <= ts) & (ts <= release_exit)
        row["release_trade_context_overlap"] = bool(overlaps.any())
        release_context_overlap += int(overlaps.any())
    report = {
        "files": rows,
        "totals": totals,
        "max_normal_monotonic_clamp_ns": max_clamp_ns,
        "normal_clamp_fraction": (
            totals["normal_monotonic_clamps"] / totals["normal_events"]
        ),
        "normal_cross_second_fraction": (
            totals["normal_clamps_crossing_second"] / totals["normal_events"]
        ),
        "cross_second_events": cross_second_events,
        "cross_second_events_overlapping_release_trade_context": release_context_overlap,
        "maybe_bad_book_days_utc": {
            str(np.datetime64(day, "D")): count
            for day, count in sorted(maybe_bad_days.items())
        },
        "cadence_rows": cadence_rows,
        "cadence_invalid_rows": cadence_invalid_rows,
        "snapshot_ts_recv_minus_ts_event_seconds": {
            "minimum": float(snapshot_delta.min() / NS_SECOND),
            "median": float(np.median(snapshot_delta) / NS_SECOND),
            "maximum": float(snapshot_delta.max() / NS_SECOND),
        },
        "interpretation": (
            "Normal records use ts_event. Rare out-of-order records are only delayed "
            "to preserve source order; snapshot records use ts_recv because their ts_event "
            "describes the historical book event represented by the snapshot."
        ),
        "all_checks_passed": (
            totals["snapshot_effective_not_ts_recv"] == 0
            and totals["effective_timeline_regressions"] == 0
            and max_clamp_ns < NS_SECOND
            and release_context_overlap == 0
            and totals["maybe_bad_book_rows_marked_valid"] == 0
            and cadence_invalid_rows == 0
            and totals["trade_side_other"] == 0
            and totals["trade_events"]
            == totals["trade_side_bid"]
            + totals["trade_side_ask"]
            + totals["trade_side_none"]
        ),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "files"}, indent=2))
    if not report["all_checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
