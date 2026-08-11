from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from gc_mbo.binary import load_cadence
from gc_mbo.vwap_entry import (
    ALL_TRADE_VWAP,
    PRICE_SCALE,
    SIDE_RESOLVED_VWAP,
    TICK_SIZE,
    _rolling_sum,
    _segments,
    _vwap_trade_totals,
)


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "artifacts/features"
OUTPUT = ROOT / "artifacts/reports/unknown_side_vwap_audit.json"
TIMESTAMPS = ROOT / "artifacts/reports/timestamp_semantics.json"
TRADE_FILES = (
    ROOT / "artifacts/models/high_confidence_v1/exit_60s/ctrader_trades.parquet",
    ROOT / "artifacts/models/lstm_seed_sweep_consensus/votes_8_trades.parquet",
    ROOT / "artifacts/models/walk_forward_lstm_seed_sweep_v1/vote8_exact_trades.parquet",
    ROOT / "artifacts/models/wait120_vote8_v1/current_exact_trades.parquet",
    ROOT / "artifacts/models/wait120_vote8_v1/walk_forward_exact_trades.parquet",
)


def main() -> None:
    release_ts = np.unique(
        np.concatenate(
            [
                pl.read_parquet(path, columns=["entry_ts"])["entry_ts"].to_numpy()
                for path in TRADE_FILES
            ]
        ).astype(np.int64)
    )
    file_rows = []
    release_rows = []
    total_known = 0.0
    total_unknown = 0.0
    total_sign_flips = 0
    total_valid = 0
    for path in sorted(FEATURES.glob("*.cadence.bin.zst")):
        rows = load_cadence(path)
        ts = rows["ts"].astype(np.int64)
        index = np.arange(len(rows))
        segment_start, _ = _segments(ts, rows["symbol"])

        known_volume, known_notional = _vwap_trade_totals(
            rows, segment_start, SIDE_RESOLVED_VWAP
        )
        total_volume, total_notional = _vwap_trade_totals(
            rows, segment_start, ALL_TRADE_VWAP
        )
        unknown_volume = total_volume - known_volume
        if (unknown_volume < -1e-6).any():
            raise RuntimeError(f"negative unknown-side volume in {path.name}")

        old_volume = _rolling_sum(known_volume, 300, segment_start)
        old_notional = _rolling_sum(known_notional, 300, segment_start)
        all_volume = _rolling_sum(total_volume, 300, segment_start)
        all_notional = _rolling_sum(total_notional, 300, segment_start)
        old_vwap = np.divide(
            old_notional,
            old_volume,
            out=np.full(len(rows), np.nan),
            where=old_volume > 0,
        ) / PRICE_SCALE
        all_vwap = np.divide(
            all_notional,
            all_volume,
            out=np.full(len(rows), np.nan),
            where=all_volume > 0,
        ) / PRICE_SCALE
        mid = (
            rows["bid_px"].astype(np.float64)
            + rows["ask_px"].astype(np.float64)
        ) / (2 * PRICE_SCALE)
        valid = (
            (index - segment_start >= 299)
            & np.isfinite(old_vwap)
            & np.isfinite(all_vwap)
        )
        difference_ticks = np.abs((all_vwap[valid] - old_vwap[valid]) / TICK_SIZE)
        sign_flips = int(
            (
                np.sign(old_vwap[valid] - mid[valid])
                != np.sign(all_vwap[valid] - mid[valid])
            ).sum()
        )
        known = float(known_volume.sum())
        unknown = float(unknown_volume.sum())
        total_known += known
        total_unknown += unknown
        total_sign_flips += sign_flips
        total_valid += int(valid.sum())
        file_rows.append(
            {
                "file": path.name,
                "known_side_volume": known,
                "unknown_side_volume_recovered": unknown,
                "unknown_fraction": unknown / (known + unknown),
                "vwap_absolute_difference_ticks": {
                    "median": float(np.median(difference_ticks)),
                    "p95": float(np.quantile(difference_ticks, 0.95)),
                    "p99": float(np.quantile(difference_ticks, 0.99)),
                    "maximum": float(difference_ticks.max()),
                },
                "vwap_side_sign_flips": sign_flips,
                "valid_rows": int(valid.sum()),
            }
        )

        positions = np.searchsorted(ts, release_ts)
        in_file = positions < len(ts)
        targets = release_ts[in_file]
        positions = positions[in_file]
        positions = positions[ts[positions] == targets]
        for position in positions:
            release_rows.append(
                {
                    "entry_ts_ns": int(ts[position]),
                    "old_vwap": float(old_vwap[position]),
                    "all_trade_vwap": float(all_vwap[position]),
                    "difference_ticks": float(
                        (all_vwap[position] - old_vwap[position]) / TICK_SIZE
                    ),
                    "old_delta_ticks": float(
                        (old_vwap[position] - mid[position]) / TICK_SIZE
                    ),
                    "all_trade_delta_ticks": float(
                        (all_vwap[position] - mid[position]) / TICK_SIZE
                    ),
                    "direction_sign_changed": bool(
                        np.sign(old_vwap[position] - mid[position])
                        != np.sign(all_vwap[position] - mid[position])
                    ),
                }
            )
        print(f"audited={len(file_rows)}/10 file={path.name}", flush=True)

    timestamp = json.loads(TIMESTAMPS.read_text(encoding="utf-8"))["totals"]
    report = {
        "trade_event_side_counts": {
            key: timestamp[key]
            for key in (
                "trade_events",
                "trade_side_bid",
                "trade_side_ask",
                "trade_side_none",
                "trade_side_other",
            )
        },
        "cadence_volume": {
            "known_side": total_known,
            "unknown_side_recovered": total_unknown,
            "unknown_fraction": total_unknown / (total_known + total_unknown),
        },
        "files": file_rows,
        "all_valid_rows": total_valid,
        "all_vwap_side_sign_flips": total_sign_flips,
        "all_vwap_side_sign_flip_fraction": total_sign_flips / total_valid,
        "release_entries": release_rows,
        "release_entry_count": len(release_rows),
        "release_entry_direction_sign_changes": sum(
            row["direction_sign_changed"] for row in release_rows
        ),
        "release_entry_max_absolute_difference_ticks": max(
            abs(row["difference_ticks"]) for row in release_rows
        ),
        "release_entry_min_absolute_old_delta_ticks": min(
            abs(row["old_delta_ticks"]) for row in release_rows
        ),
        "release_entry_max_shift_fraction_of_old_delta": max(
            abs(row["difference_ticks"]) / abs(row["old_delta_ticks"])
            for row in release_rows
            if row["old_delta_ticks"]
        ),
        "decision": (
            "Frozen models retain their trained side-resolved VWAP semantics. Before "
            "any live promotion, rebuild candidates/features/models with all-trade VWAP; "
            "do not mix corrected live features with the frozen models."
        ),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key not in {"files", "release_entries"}}, indent=2))


if __name__ == "__main__":
    main()
