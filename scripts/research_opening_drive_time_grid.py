from __future__ import annotations

import json
from datetime import date, datetime, time, timedelta, timezone
from itertools import product
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from gc_mbo.binary import load_cadence
from gc_mbo.rule_strategy import NS_SECOND, TICK_USD, build_rule_state
from gc_mbo.usd_poc import month_from_path


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "artifacts" / "features"
OUTPUT = ROOT / "artifacts" / "reports" / "mbo_rule_discovery"
NEW_YORK = ZoneInfo("America/New_York")
SPLITS = {
    "train": (202510, 202511, 202512, 202601, 202602, 202603, 202604, 202605),
    "validation": (202606,),
    "test": (202607,),
}
SIGNAL_MINUTES = (30, 40, 50, 60, 70, 80, 100)  # minutes after 08:20 ET
MOVE_THRESHOLDS = (50, 100, 150, 200)
FLOW_THRESHOLDS = (0.0, 0.05, 0.10)
FEE = 0.50


def local_ns(day: date, clock: time) -> int:
    return int(datetime.combine(day, clock, NEW_YORK).timestamp() * 1e9)


def weekday_range(ts: np.ndarray) -> list[date]:
    first = datetime.fromtimestamp(int(ts[0]) / 1e9, timezone.utc).astimezone(NEW_YORK).date()
    last = datetime.fromtimestamp(int(ts[-1]) / 1e9, timezone.utc).astimezone(NEW_YORK).date()
    output = []
    while first <= last:
        if first.weekday() < 5:
            output.append(first)
        first += timedelta(days=1)
    return output


def first_valid(state, index: int, limit: int = 300) -> int | None:
    hits = np.flatnonzero(state.valid[index : min(index + limit, len(state.valid))])
    return index + int(hits[0]) if len(hits) else None


def first_persistent(mask: np.ndarray) -> int | None:
    hits = np.flatnonzero(mask & np.r_[False, mask[:-1]])
    return int(hits[0]) if len(hits) else None


def simulate(rows: np.ndarray, month: int, split: str) -> list[dict]:
    state = build_rule_state(rows)
    ts = rows["ts"].astype(np.uint64)
    records = []
    for day in weekday_range(ts):
        reference = first_valid(
            state, int(np.searchsorted(ts, local_ns(day, time(8, 20)), side="left"))
        )
        if reference is None:
            continue
        for signal_minutes, move_threshold, flow_threshold in product(
            SIGNAL_MINUTES, MOVE_THRESHOLDS, FLOW_THRESHOLDS
        ):
            signal_clock = (
                datetime.combine(day, time(8, 20)) + timedelta(minutes=signal_minutes)
            ).time()
            signal = first_valid(
                state,
                int(np.searchsorted(ts, local_ns(day, signal_clock), side="left")),
            )
            if (
                signal is None
                or signal > state.block_end[reference]
                or rows["symbol"][signal] != rows["symbol"][reference]
            ):
                continue
            move_ticks = (state.mid[signal] - state.mid[reference]) / TICK_USD
            if abs(move_ticks) < move_threshold:
                continue
            direction = int(np.sign(move_ticks))
            oriented_flow = direction * state.trade_imb[60][signal]
            if oriented_flow < flow_threshold:
                continue
            entry = signal + 1
            if entry > state.block_end[signal] or not state.valid[entry]:
                continue
            entry_price = float(state.ask[entry] if direction > 0 else state.bid[entry])
            maximum = min(
                int(state.block_end[entry]),
                int(
                    np.searchsorted(
                        ts, int(ts[entry]) + 3_600 * NS_SECOND, side="left"
                    )
                ),
            )
            if maximum <= entry:
                continue
            path = np.arange(entry, maximum + 1, dtype=np.int64)
            liquidation = state.bid[path] if direction > 0 else state.ask[path]
            gross = direction * (liquidation - entry_price)
            best = np.maximum.accumulate(gross)
            local = first_persistent((best >= 5.0) & (best - gross >= 3.0))
            if local is None:
                execution = len(path) - 1
                reason = "time_or_block"
            else:
                execution = min(local + 1, len(path) - 1)
                reason = "profit_trail"
            records.append(
                {
                    "split": split,
                    "month": month,
                    "local_day": day.isoformat(),
                    "config_id": f"sig{signal_minutes}_m{move_threshold}_f{flow_threshold:.2f}",
                    "signal_minutes": signal_minutes,
                    "move_threshold_ticks": move_threshold,
                    "flow_threshold": flow_threshold,
                    "direction": direction,
                    "move_ticks": move_ticks,
                    "oriented_flow": oriented_flow,
                    "duration_seconds": int(path[execution] - entry),
                    "exit_reason": reason,
                    "net_pnl_usd": float(gross[execution] - FEE),
                    "mae_usd": float(np.min(gross[: execution + 1]) - FEE),
                    "mfe_usd": float(np.max(gross[: execution + 1]) - FEE),
                }
            )
    return records


def profit_factor(pnl: np.ndarray) -> float | None:
    gain = float(pnl[pnl > 0].sum())
    loss = float(-pnl[pnl < 0].sum())
    return gain / loss if loss else None


def summarize(ledger: pl.DataFrame) -> pl.DataFrame:
    monthly = ledger.group_by(["config_id", "month"]).agg(
        pl.col("net_pnl_usd").sum().alias("monthly_pnl")
    )
    rows = []
    for config_id in ledger["config_id"].unique().to_list():
        selected = ledger.filter(pl.col("config_id") == config_id)
        pnl = selected["net_pnl_usd"].to_numpy()
        by_month = monthly.filter(pl.col("config_id") == config_id)
        first = selected.row(0, named=True)
        rows.append(
            {
                "config_id": config_id,
                "signal_minutes": first["signal_minutes"],
                "move_threshold_ticks": first["move_threshold_ticks"],
                "flow_threshold": first["flow_threshold"],
                "trades": len(pnl),
                "total_pnl_usd": float(pnl.sum()),
                "mean_pnl_usd": float(pnl.mean()),
                "win_rate": float(np.mean(pnl > 0)),
                "profit_factor": profit_factor(pnl),
                "positive_months": int((by_month["monthly_pnl"] > 0).sum()),
                "months": by_month.height,
                "worst_month_usd": float(by_month["monthly_pnl"].min()),
                "worst_trade_usd": float(pnl.min()),
            }
        )
    return pl.DataFrame(rows).sort(
        ["positive_months", "total_pnl_usd"], descending=[True, True]
    )


def main() -> None:
    all_records = []
    for split, months in SPLITS.items():
        records = []
        for month in months:
            path = next(
                path
                for path in FEATURES.glob("*.cadence.bin.zst")
                if month_from_path(path) == month
            )
            part = simulate(load_cadence(path), month, split)
            records.extend(part)
            print(f"{split} {month}: {len(part)}", flush=True)
        ledger = pl.DataFrame(records)
        ledger.write_parquet(
            OUTPUT / f"opening_drive_time_grid_{split}_ledger.parquet",
            compression="zstd",
        )
        summary = summarize(ledger)
        summary.write_csv(OUTPUT / f"opening_drive_time_grid_{split}_summary.csv")
        all_records.extend(records)
    train = pl.read_csv(OUTPUT / "opening_drive_time_grid_train_summary.csv")
    robust = train.filter(
        (pl.col("positive_months") >= 6)
        & (pl.col("months") == 8)
        & (pl.col("total_pnl_usd") > 0)
        & (pl.col("profit_factor") > 1)
    )
    report = {
        "configurations": train.height,
        "robust_train": robust.height,
        "top_train": train.head(20).to_dicts(),
    }
    (OUTPUT / "opening_drive_time_grid_summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
