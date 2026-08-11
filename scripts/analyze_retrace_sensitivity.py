from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from walk_forward_consensus import load_month, stats


ROOT = Path(__file__).resolve().parents[1]
EARLY = ROOT / "artifacts/models/walk_forward_lstm_seed_sweep_v1/vote8_exact_trades.parquet"
CURRENT = ROOT / "artifacts/models/lstm_seed_sweep_consensus/votes_8_trades.parquet"
OUTPUT = ROOT / "artifacts/reports/retrace_sensitivity.json"
THRESHOLDS = (1, 2, 3, 5, 8, 10, 15, 20, 30)


def with_retrace(frame: pl.DataFrame) -> pl.DataFrame:
    if "retrace_ticks" in frame.columns:
        return frame
    parts = []
    for split in frame["split"].unique().sort().to_list():
        part = frame.filter(pl.col("split") == split)
        month = int(split.removeprefix("test_"))
        data = load_month(month)
        positions = np.searchsorted(data.ts, part["entry_ts"].to_numpy())
        if not np.array_equal(data.ts[positions], part["entry_ts"].to_numpy()):
            raise RuntimeError(f"could not map {split} entries to causal cache")
        parts.append(
            part.with_columns(pl.Series("retrace_ticks", data.retrace[positions]))
        )
    return pl.concat(parts).sort("entry_ts")


def summarize(frame: pl.DataFrame) -> dict:
    return {
        "overall": stats(frame["ctrader_net_pnl_usd"].to_numpy()),
        "splits": {
            split: stats(
                frame.filter(pl.col("split") == split)[
                    "ctrader_net_pnl_usd"
                ].to_numpy()
            )
            for split in frame["split"].unique().sort().to_list()
        },
    }


def grid(frame: pl.DataFrame) -> dict:
    return {
        str(threshold): summarize(
            frame.filter(pl.col("retrace_ticks") >= threshold)
        )
        for threshold in THRESHOLDS
    }


def leave_one_split_out(frame: pl.DataFrame) -> dict:
    rows = []
    for held in frame["split"].unique().sort().to_list():
        other = frame.filter(pl.col("split") != held)
        scored = []
        for threshold in THRESHOLDS:
            selected = other.filter(pl.col("retrace_ticks") >= threshold)
            pnl = float(selected["ctrader_net_pnl_usd"].sum())
            scored.append((pnl, selected.height, -threshold, threshold))
        chosen = int(max(scored)[-1])
        test = frame.filter(
            (pl.col("split") == held) & (pl.col("retrace_ticks") >= chosen)
        )
        rows.append(
            {
                "held_split": held,
                "chosen_minimum_retrace_ticks": chosen,
                **stats(test["ctrader_net_pnl_usd"].to_numpy()),
            }
        )
    pnl = np.asarray([row["pnl_usd"] for row in rows], dtype=float)
    return {
        "warning": (
            "Post-hoc leave-one-test-month-out diagnostic; selection months were "
            "already inspected and this is not nested prospective validation."
        ),
        "folds": rows,
        "pnl_usd": float(pnl.sum()),
        "positive_test_months": int((pnl > 0).sum()),
    }


def main() -> None:
    early = with_retrace(pl.read_parquet(EARLY).sort("entry_ts"))
    current = with_retrace(pl.read_parquet(CURRENT).sort("entry_ts"))
    report = {
        "policy": "frozen v2 8/8 entries; causal retrace depth filter only",
        "thresholds_ticks": list(THRESHOLDS),
        "early_expanding_walk_forward": grid(early),
        "current_june_july": grid(current),
        "leave_one_test_month_out": leave_one_split_out(early),
        "decision": (
            "Rejected as a release change: no threshold makes all three early test "
            "months positive, and leave-one-month-out remains positive in only 1/3."
        ),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
