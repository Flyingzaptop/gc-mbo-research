from __future__ import annotations

import argparse
import json

import numpy as np
import polars as pl

from gc_mbo.binary import load_cadence
from gc_mbo.l3_research import match_metadata_indices
from gc_mbo.l3_rules import load_alignment
from gc_mbo.rule_strategy import NS_SECOND, PRICE_SCALE, TICK_USD, build_rule_state
from gc_mbo.sixth_cache import CANDIDATE_DTYPE

from reprice_opening_drive_surface import spread_guarded_index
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


RETENTION_FRACTIONS = (0.0, 0.25, 0.50, 0.75)
ACTIVATION_SECONDS = (0, 300, 600, 900, 1_200, 1_800)
ARM_TICKS = 50
TRAIL_TICKS = 30
MAXIMUM_SECONDS = 3_600
ENTRY_SPREAD_GUARD_TICKS = 10.0


def catalog() -> list[tuple[float | None, int]]:
    return [(None, 0)] + [
        (retention, activation)
        for retention in RETENTION_FRACTIONS
        for activation in ACTIVATION_SECONDS
    ]


def config_id(retention: float | None, activation: int) -> str:
    return (
        "ret_none"
        if retention is None
        else f"ret_{int(round(retention * 100)):02d}_after_{activation:04d}s"
    )


def build() -> None:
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

            signal_ts = int(entry["entry_candidate_ts"]) - LATENCY_NS
            signal = int(np.searchsorted(ts, signal_ts, side="right") - 1)
            if signal < 0 or not state.valid[signal]:
                continue
            initial_move_usd = abs(float(entry["move_ticks"])) * TICK_USD
            reference_mid = float(state.mid[signal]) - direction * initial_move_usd

            start = int(np.searchsorted(ts, event_ts, side="right"))
            if start >= len(rows) or not state.valid[start]:
                continue
            maximum = min(
                int(state.block_end[start]),
                int(np.searchsorted(ts, event_ts + MAXIMUM_SECONDS * NS_SECOND, side="right") - 1),
            )
            if maximum < start:
                continue
            path = np.arange(start, maximum + 1, dtype=np.int64)
            liquidation = state.bid[path] if direction > 0 else state.ask[path]
            gross = direction * (liquidation - entry_price)
            best = np.maximum.accumulate(gross)
            elapsed_seconds = (ts[path].astype(np.int64) - event_ts) / NS_SECOND
            trail_mask = (best >= ARM_TICKS * TICK_USD) & (
                best - gross >= TRAIL_TICKS * TICK_USD
            )
            trail_local = first_persistent(trail_mask)
            progress_from_reference = direction * (state.mid[path] - reference_mid)

            for retention, activation in catalog():
                stop_local: int | None = None
                if retention is not None:
                    stop_hits = np.flatnonzero(
                        (elapsed_seconds >= activation)
                        & (progress_from_reference <= retention * initial_move_usd)
                    )
                    if len(stop_hits):
                        stop_local = int(stop_hits[0])

                choices = [
                    (local, reason)
                    for local, reason in (
                        (trail_local, "profit_trail"),
                        (stop_local, "opening_drive_invalidation"),
                    )
                    if local is not None
                ]
                if choices:
                    raw_local, reason = min(
                        choices,
                        key=lambda item: (item[0], item[1] != "opening_drive_invalidation"),
                    )
                else:
                    raw_local, reason = len(path) - 1, "time_or_block"

                # Stops execute immediately; delaying a protective exit for a narrow
                # spread would turn the stop into an unbounded discretionary wait.
                local = raw_local
                if reason != "opening_drive_invalidation":
                    local = spread_guarded_index(state, path, raw_local)
                records.append(
                    {
                        "config_id": config_id(retention, activation),
                        "retention_fraction": retention,
                        "activation_seconds": activation,
                        "month": month,
                        "split": MONTH_TO_SPLIT[month],
                        "trade_id": int(entry["trade_id"]),
                        "local_day": entry["local_day"],
                        "direction": direction,
                        "move_ticks": float(entry["move_ticks"]),
                        "initial_move_usd": initial_move_usd,
                        "reference_mid": reference_mid,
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
                        "decision_ts": int(ts[path[local]]),
                        "spread_wait_seconds": int(local - raw_local),
                        "candidate_ts": int(ts[path[local]]) + LATENCY_NS,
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
            FEATURES / f"opening_drive_delayed_invalidation_{month}.metadata.parquet",
            compression="zstd",
        )
        write_candidates(
            FEATURES / f"opening_drive_delayed_invalidation_{month}.candidates.bin.zst",
            values,
        )
        print(f"{month}: {part.height} delayed-invalidation exits", flush=True)


def split_metrics(frame: pl.DataFrame) -> dict:
    pnl = frame["net_pnl_usd"].to_numpy()
    monthly = frame.group_by("month").agg(pl.col("net_pnl_usd").sum().alias("pnl"))
    gains = float(pnl[pnl > 0].sum())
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
        "best_trade_usd": float(pnl.max()),
        "largest_winner_share": float(pnl.max() / gains) if gains else None,
        "minimum_cadence_mae_usd": float(frame["cadence_mae_usd"].min()),
        "median_duration_seconds": float(frame["duration_seconds"].median()),
        "maximum_exit_spread_ticks": float(frame["exit_spread_ticks"].max()),
        "exit_reasons": {
            row["exit_reason"]: row["len"]
            for row in frame.group_by("exit_reason").len().sort("exit_reason").to_dicts()
        },
    }


def reprice() -> None:
    records = []
    for month in sorted(MONTH_TO_SPLIT):
        metadata = pl.read_parquet(
            FEATURES / f"opening_drive_delayed_invalidation_{month}.metadata.parquet"
        )
        alignment = load_alignment(
            FEATURES / f"opening_drive_delayed_invalidation_{month}.asof.alignment.bin.zst"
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
                    "exit_bbo_age_ms": (
                        int(row["candidate_ts"]) - int(row["exit_event_ts"])
                    )
                    / 1_000_000.0,
                }
            )
    ledger = pl.DataFrame(records).sort(["entry_event_ts", "config_id"])
    ledger.write_parquet(
        OUTPUT / "opening_drive_delayed_invalidation_asof_50ms_ledger.parquet",
        compression="zstd",
    )

    guarded = ledger.filter(pl.col("entry_spread_ticks") <= ENTRY_SPREAD_GUARD_TICKS)
    report: dict[str, dict] = {}
    rows = []
    for cid in sorted(guarded["config_id"].unique().to_list()):
        report[cid] = {}
        for split in ("train", "validation", "test"):
            selected = guarded.filter(
                (pl.col("config_id") == cid) & (pl.col("split") == split)
            )
            result = split_metrics(selected)
            report[cid][split] = result
            rows.append({"config_id": cid, "split": split, **result})
    pl.DataFrame(rows).drop("exit_reasons").write_csv(
        OUTPUT / "opening_drive_delayed_invalidation_asof_50ms_summary.csv"
    )
    (OUTPUT / "opening_drive_delayed_invalidation_asof_50ms_summary.json").write_text(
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
