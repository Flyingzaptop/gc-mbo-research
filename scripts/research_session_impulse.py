from __future__ import annotations

import argparse
import json
from datetime import date, datetime, time, timedelta, timezone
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
TRAIN_MONTHS = tuple(range(202510, 202513)) + tuple(range(202601, 202606))
NEW_YORK = ZoneInfo("America/New_York")
FEE = 0.50
WINDOWS = {
    "overnight": (time(18, 0), -1, time(8, 20), 0),
    "london_to_comex": (time(3, 0), 0, time(8, 20), 0),
    "opening_drive": (time(8, 20), 0, time(9, 20), 0),
}


def local_ns(day: date, clock: time, offset: int = 0) -> int:
    return int(datetime.combine(day + timedelta(days=offset), clock, NEW_YORK).timestamp() * 1e9)


def local_days(ts: np.ndarray) -> list[date]:
    first = datetime.fromtimestamp(int(ts[0]) / 1e9, timezone.utc).astimezone(NEW_YORK).date()
    last = datetime.fromtimestamp(int(ts[-1]) / 1e9, timezone.utc).astimezone(NEW_YORK).date()
    days = []
    while first <= last:
        if first.weekday() < 5:
            days.append(first)
        first += timedelta(days=1)
    return days


def first_valid(state, rows: np.ndarray, start: int, end: int, symbol: int | None = None) -> int | None:
    if end <= start:
        return None
    index = np.arange(max(start, 0), min(end, len(rows)), dtype=np.int64)
    mask = state.valid[index]
    if symbol is not None:
        mask &= rows["symbol"][index] == symbol
    hits = index[mask]
    return int(hits[0]) if len(hits) else None


def simulate_month(rows: np.ndarray, month: int) -> list[dict]:
    state = build_rule_state(rows)
    ts = rows["ts"].astype(np.uint64)
    records = []
    for day in local_days(ts):
        for window_name, (start_clock, start_offset, end_clock, end_offset) in WINDOWS.items():
            start_ns = local_ns(day, start_clock, start_offset)
            end_ns = local_ns(day, end_clock, end_offset)
            start_search = int(np.searchsorted(ts, start_ns, side="left"))
            end_search = int(np.searchsorted(ts, end_ns, side="left"))
            reference = first_valid(state, rows, start_search, start_search + 300)
            signal = first_valid(state, rows, end_search, end_search + 300)
            if reference is None or signal is None:
                continue
            symbol = int(rows["symbol"][signal])
            if rows["symbol"][reference] != symbol or signal > state.block_end[reference]:
                continue
            move_ticks = (state.mid[signal] - state.mid[reference]) / TICK_USD
            raw_side = int(np.sign(move_ticks))
            if raw_side == 0:
                continue
            for threshold in (25.0, 50.0, 100.0, 200.0):
                if abs(move_ticks) < threshold:
                    continue
                for polarity_name, polarity in (("continue", 1), ("fade", -1)):
                    direction = raw_side * polarity
                    for confirmation in ("none", "flow"):
                        if confirmation == "flow" and direction * state.trade_imb[60][signal] < 0.05:
                            continue
                        entry = signal + 1
                        if entry >= len(rows) or entry > state.block_end[signal] or not state.valid[entry]:
                            continue
                        entry_price = float(state.ask[entry] if direction > 0 else state.bid[entry])
                        for duration_minutes in (60, 180, 300):
                            planned_ns = int(ts[entry]) + duration_minutes * 60 * NS_SECOND
                            planned = int(np.searchsorted(ts, planned_ns, side="left"))
                            maximum = min(planned, int(state.block_end[entry]))
                            if maximum <= entry:
                                continue
                            path = np.arange(entry, maximum + 1, dtype=np.int64)
                            liquidation = state.bid[path] if direction > 0 else state.ask[path]
                            gross = direction * (liquidation - entry_price)
                            for stop_ticks in (0.0, 50.0, 100.0):
                                stop = (
                                    np.zeros(len(path), dtype=bool)
                                    if stop_ticks == 0
                                    else gross <= -stop_ticks * TICK_USD
                                )
                                hits = np.flatnonzero(stop)
                                if len(hits):
                                    decision = int(hits[0])
                                    execution = min(decision + 1, len(path) - 1)
                                    reason = "stop"
                                else:
                                    execution = len(path) - 1
                                    reason = "time_or_block"
                                rule_id = (
                                    f"IMP_{window_name}_{polarity_name}_m{int(threshold)}_"
                                    f"{confirmation}_h{duration_minutes}_s{int(stop_ticks)}"
                                )
                                records.append(
                                    {
                                        "month": month,
                                        "local_day": day.isoformat(),
                                        "rule_id": rule_id,
                                        "direction": direction,
                                        "move_ticks": move_ticks,
                                        "entry_ts": int(ts[entry]),
                                        "exit_ts": int(ts[int(path[execution])]),
                                        "duration_seconds": int(path[execution] - entry),
                                        "exit_reason": reason,
                                        "net_pnl_usd": float(gross[execution] - FEE),
                                    }
                                )
    return records


def profit_factor(values: np.ndarray) -> float | None:
    positive = float(values[values > 0].sum())
    negative = float(-values[values < 0].sum())
    return positive / negative if negative > 0 else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--month", type=int, action="append")
    parser.add_argument("--output-prefix", default="session_impulse_train")
    args = parser.parse_args()
    selected_months = tuple(args.month) if args.month else TRAIN_MONTHS
    prefix = args.output_prefix
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records = []
    for path in sorted(FEATURES.glob("*.cadence.bin.zst")):
        month = month_from_path(path)
        if month not in selected_months:
            continue
        part = simulate_month(load_cadence(path), month)
        records.extend(part)
        print(f"{month}: {len(part):,} rule-trades", flush=True)
    ledger = pl.DataFrame(records)
    ledger.write_parquet(OUTPUT / f"{prefix}_ledger.parquet", compression="zstd")
    monthly = ledger.group_by(["rule_id", "month"]).agg(
        pl.len().alias("trades"), pl.col("net_pnl_usd").sum().alias("pnl")
    )
    rows = []
    for rule_id in ledger["rule_id"].unique().to_list():
        pnl = ledger.filter(pl.col("rule_id") == rule_id)["net_pnl_usd"].to_numpy()
        by_month = monthly.filter(pl.col("rule_id") == rule_id)
        rows.append(
            {
                "rule_id": rule_id,
                "trades": len(pnl),
                "total_pnl": float(pnl.sum()),
                "mean_pnl": float(pnl.mean()),
                "win_rate": float(np.mean(pnl > 0)),
                "profit_factor": profit_factor(pnl),
                "positive_months": int((by_month["pnl"] > 0).sum()),
                "months_traded": by_month.height,
                "worst_month": float(by_month["pnl"].min()),
            }
        )
    summary = pl.DataFrame(rows).sort(
        ["positive_months", "total_pnl"], descending=[True, True]
    )
    summary.write_csv(OUTPUT / f"{prefix}_summary.csv")
    qualified = summary.filter(
        (pl.col("positive_months") >= 6)
        & (pl.col("months_traded") == 8)
        & (pl.col("total_pnl") > 0)
        & (pl.col("trades") >= 80)
        & (pl.col("profit_factor") > 1)
    )
    report = {
        "rules": summary.height,
        "ledger_rows": ledger.height,
        "qualified_rules": qualified.height,
        "qualification": ">=6/8 positive months, all months traded, positive total, >=80 trades, PF>1",
        "top": summary.head(10).to_dicts(),
    }
    (OUTPUT / f"{prefix}_summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
