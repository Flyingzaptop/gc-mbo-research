from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import zstandard as zstd

from gc_mbo.binary import load_cadence
from gc_mbo.l3_research import match_metadata_indices
from gc_mbo.l3_rules import load_alignment
from gc_mbo.rule_strategy import NS_SECOND, PRICE_SCALE, build_rule_state
from gc_mbo.sixth_cache import CANDIDATE_DTYPE, CANDIDATE_MAGIC
from gc_mbo.usd_poc import month_from_path


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "artifacts" / "features"
OUTPUT = ROOT / "artifacts" / "reports" / "mbo_rule_discovery"
RULE_ID = "IMP_opening_drive_continue_m100_flow_h60_s0"
TRAIN_MONTHS = (202510, 202511, 202512, 202601, 202602, 202603, 202604, 202605)
SPLITS = {"train": TRAIN_MONTHS, "validation": (202606,), "test": (202607,)}
MONTH_TO_SPLIT = {
    month: split for split, months in SPLITS.items() for month in months
}
TRAIL_ARM_USD = 5.0
TRAIL_DRAWDOWN_USD = 3.0
TRAIL_MIN_HOLD_SECONDS = 300
TRAIL_MAX_HOLD_SECONDS = 3_600
LATENCY_NS = 50_000_000


def write_candidates(path: Path, values: np.ndarray) -> None:
    with path.open("wb") as output:
        with zstd.ZstdCompressor(level=3).stream_writer(output, closefd=False) as writer:
            writer.write(CANDIDATE_MAGIC)
            writer.write(CANDIDATE_DTYPE.itemsize.to_bytes(4, "little"))
            writer.write((1).to_bytes(4, "little"))
            writer.write(values.tobytes())


def build() -> None:
    rows = []
    trade_number = 0
    for split in SPLITS:
        ledger = pl.read_parquet(OUTPUT / f"session_impulse_{split}_ledger.parquet").filter(
            pl.col("rule_id") == RULE_ID
        )
        for trade in ledger.iter_rows(named=True):
            signal_ts = int(trade["entry_ts"]) - 1_000_000_000
            for kind, decision_ts in (
                ("entry", signal_ts + 50_000_000),
                ("exit", signal_ts + 3_600_000_000_000 + 50_000_000),
            ):
                rows.append(
                    {
                        "month": int(trade["month"]),
                        "split": split,
                        "trade_id": trade_number,
                        "local_day": trade["local_day"],
                        "direction": int(trade["direction"]),
                        "move_ticks": float(trade["move_ticks"]),
                        "kind": kind,
                        "candidate_ts": decision_ts,
                    }
                )
            trade_number += 1
    metadata = pl.DataFrame(rows)
    for month in metadata["month"].unique().sort().to_list():
        part = metadata.filter(pl.col("month") == month).sort(["candidate_ts", "trade_id", "kind"])
        values = np.zeros(part.height, dtype=CANDIDATE_DTYPE)
        values["decision_ts"] = part["candidate_ts"].to_numpy()
        values["entry_ts"] = values["decision_ts"]
        values["exit_ts"] = values["decision_ts"]
        values["episode"] = np.arange(part.height, dtype=np.uint32)
        values["day"] = (values["decision_ts"] // np.uint64(86_400_000_000_000)).astype(np.int32)
        values["direction"] = part["direction"].to_numpy()
        values["executed"] = 1
        part.write_parquet(FEATURES / f"session_candidate_{month}.metadata.parquet", compression="zstd")
        write_candidates(FEATURES / f"session_candidate_{month}.candidates.bin.zst", values)
        print(f"{month}: {part.height} alignment points", flush=True)


def profit_factor(values: np.ndarray) -> float | None:
    positive = float(values[values > 0].sum())
    negative = float(-values[values < 0].sum())
    return positive / negative if negative > 0 else None


def reprice(*, asof: bool = False) -> None:
    records = []
    for month in sorted(MONTH_TO_SPLIT):
        path = FEATURES / f"session_candidate_{month}.metadata.parquet"
        metadata = pl.read_parquet(path)
        qualifier = ".asof" if asof else ""
        alignment = load_alignment(
            FEATURES / f"session_candidate_{month}{qualifier}.alignment.bin.zst"
        )
        index = match_metadata_indices(metadata["candidate_ts"].to_numpy(), alignment["candidate_ts"])
        matched = metadata[index].with_columns(
            pl.Series("bid_px", alignment["bid_px"]),
            pl.Series("ask_px", alignment["ask_px"]),
            pl.Series("event_ts", alignment["event_ts"]),
        )
        for trade_id in matched["trade_id"].unique().to_list():
            trade = matched.filter(pl.col("trade_id") == trade_id)
            if trade.height != 2 or set(trade["kind"].to_list()) != {"entry", "exit"}:
                continue
            entry = trade.filter(pl.col("kind") == "entry").row(0, named=True)
            exit_row = trade.filter(pl.col("kind") == "exit").row(0, named=True)
            direction = int(entry["direction"])
            entry_price = (entry["ask_px"] if direction > 0 else entry["bid_px"]) / 1e9
            exit_price = (exit_row["bid_px"] if direction > 0 else exit_row["ask_px"]) / 1e9
            records.append(
                {
                    "trade_id": trade_id,
                    "month": month,
                    "split": entry["split"],
                    "local_day": entry["local_day"],
                    "direction": direction,
                    "move_ticks": entry["move_ticks"],
                    "entry_event_ts": entry["event_ts"],
                    "exit_event_ts": exit_row["event_ts"],
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "net_pnl_usd": direction * (exit_price - entry_price) - 0.50,
                }
            )
    ledger = pl.DataFrame(records).sort("trade_id")
    output_stem = "session_candidate_asof_50ms" if asof else "session_candidate_exact_50ms"
    ledger.write_parquet(OUTPUT / f"{output_stem}_ledger.parquet", compression="zstd")
    summary = {}
    for split in ("train", "validation", "test"):
        values = ledger.filter(pl.col("split") == split)["net_pnl_usd"].to_numpy()
        summary[split] = {
            "trades": len(values),
            "total_pnl_usd": float(values.sum()),
            "mean_pnl_usd": float(values.mean()),
            "win_rate": float(np.mean(values > 0)),
            "profit_factor": profit_factor(values),
            "worst_trade": float(values.min()),
            "best_trade": float(values.max()),
        }
    (OUTPUT / f"{output_stem}_metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


def cadence_path(month: int) -> Path:
    matches = [
        path
        for path in FEATURES.glob("*.cadence.bin.zst")
        if month_from_path(path) == month
    ]
    if len(matches) != 1:
        raise RuntimeError(f"expected one cadence file for {month}, found {len(matches)}")
    return matches[0]


def matched_entries(month: int) -> pl.DataFrame:
    metadata = pl.read_parquet(FEATURES / f"session_candidate_{month}.metadata.parquet")
    asof_path = FEATURES / f"session_candidate_{month}.asof.alignment.bin.zst"
    alignment = load_alignment(
        asof_path
        if asof_path.exists()
        else FEATURES / f"session_candidate_{month}.alignment.bin.zst"
    )
    index = match_metadata_indices(metadata["candidate_ts"].to_numpy(), alignment["candidate_ts"])
    return (
        metadata[index]
        .with_columns(
            pl.Series("entry_bid_px", alignment["bid_px"]),
            pl.Series("entry_ask_px", alignment["ask_px"]),
            pl.Series("entry_event_ts", alignment["event_ts"]),
            pl.Series("entry_candidate_ts", alignment["candidate_ts"]),
        )
        .filter(pl.col("kind") == "entry")
        .sort("trade_id")
    )


def first_persistent(mask: np.ndarray) -> int | None:
    if len(mask) < 2:
        return None
    hits = np.flatnonzero(mask & np.r_[False, mask[:-1]])
    return int(hits[0]) if len(hits) else None


def build_trailing() -> None:
    """Build 50 ms exit decisions using exact event-level entry fills.

    The trailing state is observed only on completed one-second cadence rows.  The
    resulting decision timestamp is shifted by 50 ms and replayed through raw MBO
    separately, so the exit quote is not borrowed from the cadence snapshot.
    """

    for month in sorted(MONTH_TO_SPLIT):
        rows = load_cadence(cadence_path(month))
        state = build_rule_state(rows)
        ts = rows["ts"].astype(np.uint64)
        output_rows: list[dict] = []
        for entry in matched_entries(month).iter_rows(named=True):
            direction = int(entry["direction"])
            event_ts = int(entry["entry_event_ts"])
            entry_price = (
                int(entry["entry_ask_px"]) if direction > 0 else int(entry["entry_bid_px"])
            ) / PRICE_SCALE
            start = int(np.searchsorted(ts, event_ts, side="right"))
            if start >= len(rows) or not state.valid[start]:
                continue
            maximum_ts = event_ts + TRAIL_MAX_HOLD_SECONDS * NS_SECOND
            maximum = min(
                int(state.block_end[start]),
                int(np.searchsorted(ts, maximum_ts, side="right") - 1),
            )
            if maximum < start:
                continue
            path = np.arange(start, maximum + 1, dtype=np.int64)
            liquidation = state.bid[path] if direction > 0 else state.ask[path]
            gross = direction * (liquidation - entry_price)
            elapsed = ts[path].astype(np.int64) - event_ts
            best = np.maximum.accumulate(gross)
            armed_drawdown = (
                (elapsed >= TRAIL_MIN_HOLD_SECONDS * NS_SECOND)
                & (best >= TRAIL_ARM_USD)
                & (best - gross >= TRAIL_DRAWDOWN_USD)
            )
            local = first_persistent(armed_drawdown)
            if local is None:
                decision_ts = min(maximum_ts, int(ts[path[-1]]))
                local = len(path) - 1
                reason = "time_or_block"
            else:
                decision_ts = int(ts[path[local]])
                reason = "profit_trail"
            output_rows.append(
                {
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
                    "exit_reason": reason,
                    "decision_ts": decision_ts,
                    "candidate_ts": decision_ts + LATENCY_NS,
                    "cadence_mae_usd": float(np.min(gross[: local + 1]) - 0.50),
                    "cadence_mfe_usd": float(np.max(gross[: local + 1]) - 0.50),
                }
            )
        part = pl.DataFrame(output_rows).sort(["candidate_ts", "trade_id"])
        values = np.zeros(part.height, dtype=CANDIDATE_DTYPE)
        values["decision_ts"] = part["candidate_ts"].to_numpy()
        values["entry_ts"] = values["decision_ts"]
        values["exit_ts"] = values["decision_ts"]
        values["episode"] = np.arange(part.height, dtype=np.uint32)
        values["day"] = (values["decision_ts"] // np.uint64(86_400_000_000_000)).astype(np.int32)
        values["direction"] = part["direction"].to_numpy()
        values["executed"] = 1
        part.write_parquet(
            FEATURES / f"session_candidate_trailing_{month}.metadata.parquet",
            compression="zstd",
        )
        write_candidates(
            FEATURES / f"session_candidate_trailing_{month}.candidates.bin.zst",
            values,
        )
        print(
            f"{month}: {part.height} trailing exits "
            f"({part.filter(pl.col('exit_reason') == 'profit_trail').height} triggered)",
            flush=True,
        )


def max_drawdown(values: np.ndarray) -> float:
    equity = np.r_[0.0, np.cumsum(values)]
    return float(np.max(np.maximum.accumulate(equity) - equity))


def reprice_trailing() -> None:
    records = []
    for month in sorted(MONTH_TO_SPLIT):
        metadata = pl.read_parquet(
            FEATURES / f"session_candidate_trailing_{month}.metadata.parquet"
        )
        alignment = load_alignment(
            FEATURES / f"session_candidate_trailing_{month}.alignment.bin.zst"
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
                    "duration_seconds": (
                        int(row["exit_event_ts"]) - int(row["entry_event_ts"])
                    ) / NS_SECOND,
                    "net_pnl_usd": direction * (exit_price - float(row["entry_price"])) - 0.50,
                    "entry_alignment_delay_ms": (
                        int(row["entry_event_ts"]) - int(row["entry_candidate_ts"])
                    ) / 1_000_000.0,
                    "exit_alignment_delay_ms": (
                        int(row["exit_event_ts"]) - int(row["candidate_ts"])
                    ) / 1_000_000.0,
                }
            )
    ledger = pl.DataFrame(records).sort(["entry_event_ts", "trade_id"])
    ledger.write_parquet(
        OUTPUT / "session_candidate_trailing_exact_50ms_ledger.parquet",
        compression="zstd",
    )
    summary = {}
    for split in ("train", "validation", "test"):
        selected = ledger.filter(pl.col("split") == split)
        values = selected["net_pnl_usd"].to_numpy()
        summary[split] = {
            "trades": len(values),
            "total_pnl_usd": float(values.sum()),
            "mean_pnl_usd": float(values.mean()),
            "win_rate": float(np.mean(values > 0)),
            "profit_factor": profit_factor(values),
            "max_trade_equity_drawdown_usd": max_drawdown(values),
            "worst_trade": float(values.min()),
            "best_trade": float(values.max()),
            "worst_cadence_mae_usd": float(selected["cadence_mae_usd"].min()),
            "median_duration_seconds": float(selected["duration_seconds"].median()),
            "profit_trail_exits": selected.filter(
                pl.col("exit_reason") == "profit_trail"
            ).height,
        }
    (OUTPUT / "session_candidate_trailing_exact_50ms_metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        choices=(
            "build",
            "reprice",
            "reprice-asof",
            "build-trailing",
            "reprice-trailing",
        ),
    )
    args = parser.parse_args()
    if args.mode == "build":
        build()
    elif args.mode == "reprice":
        reprice()
    elif args.mode == "reprice-asof":
        reprice(asof=True)
    elif args.mode == "build-trailing":
        build_trailing()
    else:
        reprice_trailing()


if __name__ == "__main__":
    main()
