from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import polars as pl

from gc_mbo.binary import load_cadence
from gc_mbo.l3_research import match_metadata_indices
from gc_mbo.l3_rules import load_alignment
from gc_mbo.rule_strategy import NS_SECOND, PRICE_SCALE, build_rule_state
from gc_mbo.sixth_cache import CANDIDATE_DTYPE

from reprice_session_candidate import (
    FEATURES,
    LATENCY_NS,
    MONTH_TO_SPLIT,
    OUTPUT,
    cadence_path,
    first_persistent,
    matched_entries,
    profit_factor,
    write_candidates,
)


ARM_TICKS = (40, 45, 50, 55, 60)
TRAIL_TICKS = (20, 30, 40)
MINIMUM_SECONDS = (0, 180, 300)
SPREAD_GUARDS = (0, 10)
MAXIMUM_SECONDS = 3_600
SPREAD_WAIT_SECONDS = 60


def catalog() -> list[dict]:
    return [
        {
            "config_id": f"min{minimum}_a{arm}_t{trail}_xg{guard}",
            "minimum_seconds": minimum,
            "arm_ticks": arm,
            "trail_ticks": trail,
            "exit_spread_guard_ticks": guard,
        }
        for minimum, arm, trail, guard in product(
            MINIMUM_SECONDS, ARM_TICKS, TRAIL_TICKS, SPREAD_GUARDS
        )
        if trail <= arm
    ]


def spread_guarded_index(
    state,
    path: np.ndarray,
    local: int,
    maximum_wait_seconds: int = SPREAD_WAIT_SECONDS,
) -> int:
    last = min(local + maximum_wait_seconds, len(path) - 1)
    hits = np.flatnonzero(state.spread_ticks[path[local : last + 1]] <= 10.0)
    # A live strategy cannot know at ``local`` that no normal quote will arrive.
    # If none appears, honour the bounded wait and liquidate at its end.
    return local + int(hits[0]) if len(hits) else last


def build() -> None:
    configs = catalog()
    for month in sorted(MONTH_TO_SPLIT):
        rows = load_cadence(cadence_path(month))
        state = build_rule_state(rows)
        ts = rows["ts"].astype(np.uint64)
        records: list[dict] = []
        for entry in matched_entries(month).iter_rows(named=True):
            direction = int(entry["direction"])
            event_ts = int(entry["entry_event_ts"])
            entry_price = (
                int(entry["entry_ask_px"]) if direction > 0 else int(entry["entry_bid_px"])
            ) / PRICE_SCALE
            start = int(np.searchsorted(ts, event_ts, side="right"))
            if start >= len(rows) or not state.valid[start]:
                continue
            target_ts = event_ts + MAXIMUM_SECONDS * NS_SECOND
            maximum = min(
                int(state.block_end[start]),
                int(np.searchsorted(ts, target_ts, side="right") - 1),
            )
            if maximum < start:
                continue
            path = np.arange(start, maximum + 1, dtype=np.int64)
            liquidation = state.bid[path] if direction > 0 else state.ask[path]
            gross = direction * (liquidation - entry_price)
            elapsed = ts[path].astype(np.int64) - event_ts
            best = np.maximum.accumulate(gross)
            for config in configs:
                mask = (
                    (elapsed >= config["minimum_seconds"] * NS_SECOND)
                    & (best >= config["arm_ticks"] * 0.10)
                    & (best - gross >= config["trail_ticks"] * 0.10)
                )
                local = first_persistent(mask)
                if local is None:
                    local = len(path) - 1
                    reason = "time_or_block"
                else:
                    reason = "profit_trail"
                raw_local = local
                if config["exit_spread_guard_ticks"]:
                    local = spread_guarded_index(state, path, local)
                decision_ts = int(ts[path[local]])
                records.append(
                    {
                        **config,
                        "month": month,
                        "split": MONTH_TO_SPLIT[month],
                        "trade_id": int(entry["trade_id"]),
                        "local_day": entry["local_day"],
                        "direction": direction,
                        "move_ticks": float(entry["move_ticks"]),
                        "entry_candidate_ts": int(entry["entry_candidate_ts"]),
                        "entry_event_ts": event_ts,
                        "entry_bid_px": int(entry["entry_bid_px"]),
                        "entry_ask_px": int(entry["entry_ask_px"]),
                        "entry_price": entry_price,
                        "entry_spread_ticks": (
                            int(entry["entry_ask_px"]) - int(entry["entry_bid_px"])
                        )
                        / 100_000_000.0,
                        "exit_reason": reason,
                        "raw_decision_ts": int(ts[path[raw_local]]),
                        "decision_ts": decision_ts,
                        "spread_wait_seconds": int(local - raw_local),
                        "candidate_ts": decision_ts + LATENCY_NS,
                        "cadence_mae_usd": float(np.min(gross[: local + 1]) - 0.50),
                        "cadence_mfe_usd": float(np.max(gross[: local + 1]) - 0.50),
                    }
                )
        part = pl.DataFrame(records).sort(["candidate_ts", "trade_id", "config_id"])
        values = np.zeros(part.height, dtype=CANDIDATE_DTYPE)
        values["decision_ts"] = part["candidate_ts"].to_numpy()
        values["entry_ts"] = values["decision_ts"]
        values["exit_ts"] = values["decision_ts"]
        values["episode"] = np.arange(part.height, dtype=np.uint32)
        values["day"] = (values["decision_ts"] // np.uint64(86_400_000_000_000)).astype(np.int32)
        values["direction"] = part["direction"].to_numpy()
        values["executed"] = 1
        part.write_parquet(
            FEATURES / f"opening_drive_surface_{month}.metadata.parquet",
            compression="zstd",
        )
        write_candidates(
            FEATURES / f"opening_drive_surface_{month}.candidates.bin.zst", values
        )
        print(f"{month}: {part.height} surface exits", flush=True)


def metrics(selected: pl.DataFrame) -> dict:
    pnl = selected["net_pnl_usd"].to_numpy()
    monthly = selected.group_by("month").agg(pl.col("net_pnl_usd").sum().alias("pnl"))
    equity = np.r_[0.0, np.cumsum(pnl)]
    drawdown = np.maximum.accumulate(equity) - equity
    return {
        "trades": len(pnl),
        "total_pnl_usd": float(pnl.sum()),
        "mean_pnl_usd": float(pnl.mean()),
        "win_rate": float(np.mean(pnl > 0)),
        "profit_factor": profit_factor(pnl),
        "positive_months": int((monthly["pnl"] > 0).sum()),
        "months": monthly.height,
        "worst_month_usd": float(monthly["pnl"].min()),
        "worst_trade_usd": float(pnl.min()),
        "max_trade_equity_drawdown_usd": float(drawdown.max()),
        "median_duration_seconds": float(selected["duration_seconds"].median()),
        "median_exit_spread_ticks": float(selected["exit_spread_ticks"].median()),
        "maximum_exit_spread_ticks": float(selected["exit_spread_ticks"].max()),
        "median_entry_bbo_age_ms": float(selected["entry_bbo_age_ms"].median()),
        "maximum_entry_bbo_age_ms": float(selected["entry_bbo_age_ms"].max()),
        "median_exit_bbo_age_ms": float(selected["exit_bbo_age_ms"].median()),
        "maximum_exit_bbo_age_ms": float(selected["exit_bbo_age_ms"].max()),
    }


def reprice() -> None:
    records = []
    for month in sorted(MONTH_TO_SPLIT):
        metadata = pl.read_parquet(
            FEATURES / f"opening_drive_surface_{month}.metadata.parquet"
        )
        alignment = load_alignment(
            FEATURES / f"opening_drive_surface_{month}.asof.alignment.bin.zst"
        )
        index = match_metadata_indices(metadata["candidate_ts"].to_numpy(), alignment["candidate_ts"])
        matched = metadata[index].with_columns(
            pl.Series("exit_bid_px", alignment["bid_px"]),
            pl.Series("exit_ask_px", alignment["ask_px"]),
            pl.Series("exit_event_ts", alignment["event_ts"]),
        )
        for row in matched.iter_rows(named=True):
            direction = int(row["direction"])
            exit_price = (
                int(row["exit_bid_px"]) if direction > 0 else int(row["exit_ask_px"])
            ) / PRICE_SCALE
            records.append(
                {
                    **row,
                    "exit_price": exit_price,
                    "exit_spread_ticks": (
                        int(row["exit_ask_px"]) - int(row["exit_bid_px"])
                    )
                    / 100_000_000.0,
                    "duration_seconds": (
                        int(row["exit_event_ts"]) - int(row["entry_event_ts"])
                    )
                    / NS_SECOND,
                    "net_pnl_usd": direction * (exit_price - float(row["entry_price"])) - 0.50,
                    "entry_bbo_age_ms": (
                        int(row["entry_candidate_ts"]) - int(row["entry_event_ts"])
                    )
                    / 1_000_000.0,
                    "exit_bbo_age_ms": (
                        int(row["candidate_ts"]) - int(row["exit_event_ts"])
                    )
                    / 1_000_000.0,
                }
            )
    ledger = pl.DataFrame(records).sort(["entry_event_ts", "config_id"])
    ledger.write_parquet(
        OUTPUT / "opening_drive_surface_asof_50ms_ledger.parquet",
        compression="zstd",
    )
    summary_rows = []
    for split in ("train", "validation", "test"):
        split_rows = ledger.filter(pl.col("split") == split)
        for entry_guard in (0, 5, 8, 10, 15, 30):
            guarded = (
                split_rows
                if entry_guard == 0
                else split_rows.filter(pl.col("entry_spread_ticks") <= entry_guard)
            )
            for config_id in guarded["config_id"].unique().to_list():
                selected = guarded.filter(pl.col("config_id") == config_id)
                first = selected.row(0, named=True)
                summary_rows.append(
                    {
                        "split": split,
                        "entry_spread_guard_ticks": entry_guard,
                        "config_id": config_id,
                        "minimum_seconds": first["minimum_seconds"],
                        "arm_ticks": first["arm_ticks"],
                        "trail_ticks": first["trail_ticks"],
                        "exit_spread_guard_ticks": first["exit_spread_guard_ticks"],
                        **metrics(selected),
                    }
                )
    summary = pl.DataFrame(summary_rows).sort(
        ["split", "entry_spread_guard_ticks", "positive_months", "total_pnl_usd"],
        descending=[False, False, True, True],
    )
    summary.write_csv(OUTPUT / "opening_drive_surface_asof_50ms_summary.csv")
    report = {
        "configs": len(catalog()),
        "rows": ledger.height,
        "top_train_entry_guard_10": summary.filter(
            (pl.col("split") == "train")
            & (pl.col("entry_spread_guard_ticks") == 10)
        )
        .head(20)
        .to_dicts(),
    }
    (OUTPUT / "opening_drive_surface_asof_50ms_summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("build", "reprice"))
    args = parser.parse_args()
    build() if args.mode == "build" else reprice()


if __name__ == "__main__":
    main()
