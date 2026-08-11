from __future__ import annotations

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


def local_ns(day: date, clock: time) -> int:
    return int(datetime.combine(day, clock, NEW_YORK).timestamp() * 1_000_000_000)


def local_days(ts: np.ndarray) -> list[date]:
    first = datetime.fromtimestamp(int(ts[0]) / 1e9, timezone.utc).astimezone(NEW_YORK).date()
    last = datetime.fromtimestamp(int(ts[-1]) / 1e9, timezone.utc).astimezone(NEW_YORK).date()
    days = []
    while first <= last:
        if first.weekday() < 5:
            days.append(first)
        first += timedelta(days=1)
    return days


def flow_confirmation(state, index: np.ndarray, direction: int, mode: str) -> np.ndarray:
    if mode == "none":
        return np.ones(len(index), dtype=bool)
    mask = direction * state.trade_imb[60][index] >= 0.05
    if mode == "flow_book":
        mask &= direction * state.book_flow[60][index] >= 0.0
    return mask


def simulate_month(rows: np.ndarray, month: int) -> list[dict]:
    state = build_rule_state(rows)
    ts = rows["ts"].astype(np.uint64)
    records = []
    for day in local_days(ts):
        opening = local_ns(day, time(8, 20))
        entry_end = int(np.searchsorted(ts, local_ns(day, time(12, 0)), side="right") - 1)
        time_exit = int(np.searchsorted(ts, local_ns(day, time(13, 20)), side="right") - 1)
        range_start = int(np.searchsorted(ts, opening, side="left"))
        for range_minutes in (15, 30, 60):
            range_end = int(
                np.searchsorted(ts, opening + range_minutes * 60 * NS_SECOND, side="left")
            )
            if range_end <= range_start or entry_end <= range_end or range_end >= len(rows):
                continue
            rindex = np.arange(range_start, range_end, dtype=np.int64)
            rindex = rindex[state.valid[rindex]]
            if len(rindex) < max(60, range_minutes * 30):
                continue
            symbol = rows["symbol"][rindex[-1]]
            rindex = rindex[rows["symbol"][rindex] == symbol]
            if len(rindex) < max(60, range_minutes * 30):
                continue
            high = float(state.mid[rindex].max())
            low = float(state.mid[rindex].min())
            midpoint = (high + low) * 0.5
            range_ticks = (high - low) / TICK_USD
            if not 10 <= range_ticks <= 500:
                continue
            search_end = min(entry_end, int(state.block_end[range_end]))
            search = np.arange(range_end, search_end + 1, dtype=np.int64)
            for buffer_ticks in (1, 3):
                raw = np.where(
                    state.mid[search] >= high + buffer_ticks * TICK_USD,
                    1,
                    np.where(state.mid[search] <= low - buffer_ticks * TICK_USD, -1, 0),
                ).astype(np.int8)
                persistent = (raw != 0) & np.r_[False, raw[:-1] == raw[1:]]
                breakout_hits = np.flatnonzero(persistent)
                if not len(breakout_hits):
                    continue
                breakout_local = int(breakout_hits[0])
                breakout_direction = int(raw[breakout_local])
                after = search[breakout_local + 1 :]
                if not len(after):
                    continue
                inside = (
                    state.mid[after] <= high
                    if breakout_direction > 0
                    else state.mid[after] >= low
                )
                direction = -breakout_direction
                for confirmation in ("none", "flow", "flow_book"):
                    confirmed = (
                        inside
                        & state.valid[after]
                        & (rows["symbol"][after] == symbol)
                        & flow_confirmation(state, after, direction, confirmation)
                    )
                    recross = confirmed & np.r_[False, confirmed[:-1]]
                    recross_hits = np.flatnonzero(recross)
                    if not len(recross_hits):
                        continue
                    signal = int(after[int(recross_hits[0])])
                    entry = signal + 1
                    if entry >= len(rows) or entry > state.block_end[signal] or not state.valid[entry]:
                        continue
                    entry_price = float(state.ask[entry] if direction > 0 else state.bid[entry])
                    maximum = min(time_exit, int(state.block_end[entry]))
                    if maximum <= entry:
                        continue
                    path = np.arange(entry, maximum + 1, dtype=np.int64)
                    liquidation = state.bid[path] if direction > 0 else state.ask[path]
                    gross = direction * (liquidation - entry_price)
                    for risk_fraction in (0.25, 0.50):
                        for stop_cap in (30.0, 50.0, 75.0, 100.0, 150.0):
                            risk_ticks = float(
                                np.clip(range_ticks * risk_fraction, 15.0, stop_cap)
                            )
                            stop = gross <= -risk_ticks * TICK_USD
                            for target_name, target_price in (
                                ("mid", midpoint),
                                ("opposite", high if direction > 0 else low),
                            ):
                                target = (
                                    liquidation >= target_price
                                    if direction > 0
                                    else liquidation <= target_price
                                )
                                hits = np.flatnonzero(stop | target)
                                if len(hits):
                                    decision = int(hits[0])
                                    execution = min(decision + 1, len(path) - 1)
                                    reason = "stop" if stop[decision] else "target"
                                else:
                                    execution = len(path) - 1
                                    reason = "time_or_block"
                                rule_id = (
                                    f"OFB_r{range_minutes}_b{buffer_ticks}_{confirmation}_"
                                    f"s{risk_fraction:.2f}_c{int(stop_cap)}_{target_name}"
                                )
                                records.append(
                                    {
                                        "month": month,
                                        "local_day": day.isoformat(),
                                        "rule_id": rule_id,
                                        "direction": direction,
                                        "entry_ts": int(ts[entry]),
                                        "exit_ts": int(ts[int(path[execution])]),
                                        "range_ticks": range_ticks,
                                        "risk_ticks": risk_ticks,
                                        "stop_cap_ticks": stop_cap,
                                        "duration_seconds": int(path[execution] - entry),
                                        "exit_reason": reason,
                                        "net_pnl_usd": float(gross[execution] - FEE),
                                    }
                                )
                    # Structural invalidation: the false-break thesis is wrong
                    # only after price holds outside the breached OR boundary
                    # again.  This is causal and avoids an arbitrary wide stop.
                    for stop_buffer in (0.0, 1.0, 3.0):
                        invalidation_price = (
                            low - stop_buffer * TICK_USD
                            if direction > 0
                            else high + stop_buffer * TICK_USD
                        )
                        invalid_raw = (
                            liquidation <= invalidation_price
                            if direction > 0
                            else liquidation >= invalidation_price
                        )
                        invalid = invalid_raw & np.r_[False, invalid_raw[:-1]]
                        for target_name, target_price in (
                            ("mid", midpoint),
                            ("opposite", high if direction > 0 else low),
                        ):
                            target = (
                                liquidation >= target_price
                                if direction > 0
                                else liquidation <= target_price
                            )
                            hits = np.flatnonzero(invalid | target)
                            if len(hits):
                                decision = int(hits[0])
                                execution = min(decision + 1, len(path) - 1)
                                reason = "invalidation" if invalid[decision] else "target"
                            else:
                                execution = len(path) - 1
                                reason = "time_or_block"
                            rule_id = (
                                f"OFBINV_r{range_minutes}_b{buffer_ticks}_{confirmation}_"
                                f"ib{int(stop_buffer)}_{target_name}"
                            )
                            records.append(
                                {
                                    "month": month,
                                    "local_day": day.isoformat(),
                                    "rule_id": rule_id,
                                    "direction": direction,
                                    "entry_ts": int(ts[entry]),
                                    "exit_ts": int(ts[int(path[execution])]),
                                    "range_ticks": range_ticks,
                                    "risk_ticks": None,
                                    "stop_cap_ticks": None,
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
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records = []
    for path in sorted(FEATURES.glob("*.cadence.bin.zst")):
        month = month_from_path(path)
        if month not in TRAIN_MONTHS:
            continue
        part = simulate_month(load_cadence(path), month)
        records.extend(part)
        print(f"{month}: {len(part):,} rule-trades", flush=True)
    ledger = pl.DataFrame(records)
    ledger.write_parquet(OUTPUT / "session_false_break_train_ledger.parquet", compression="zstd")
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
    summary.write_csv(OUTPUT / "session_false_break_train_summary.csv")
    qualified = summary.filter(
        (pl.col("positive_months") >= 6)
        & (pl.col("months_traded") == 8)
        & (pl.col("total_pnl") > 0)
        & (pl.col("trades") >= 80)
        & (pl.col("profit_factor") > 1)
    )
    report = {
        "rules": 468,
        "ledger_rows": ledger.height,
        "qualified_rules": qualified.height,
        "qualification": ">=6/8 positive months, all months traded, positive total, >=80 trades, PF>1",
        "top": summary.head(10).to_dicts(),
    }
    (OUTPUT / "session_false_break_train_summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
