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
COMMISSION_ROUND_TRIP = 0.50


def local_ns(day: date, clock: time) -> int:
    return int(datetime.combine(day, clock, NEW_YORK).timestamp() * 1_000_000_000)


def local_days(ts: np.ndarray) -> list[date]:
    first = datetime.fromtimestamp(int(ts[0]) / 1e9, timezone.utc).astimezone(NEW_YORK).date()
    last = datetime.fromtimestamp(int(ts[-1]) / 1e9, timezone.utc).astimezone(NEW_YORK).date()
    output = []
    current = first
    while current <= last:
        if current.weekday() < 5:
            output.append(current)
        current += timedelta(days=1)
    return output


def catalog() -> list[dict]:
    rules = []
    for range_minutes in (15, 30, 60):
        for buffer_ticks in (1, 3):
            for confirmation in ("none", "flow", "flow_book"):
                for risk_fraction in (0.25, 0.50):
                    for reward_risk in (0.0, 1.0, 2.0):
                        rules.append(
                            {
                                "id": (
                                    f"ORB_r{range_minutes}_b{buffer_ticks}_{confirmation}_"
                                    f"s{risk_fraction:.2f}_t{reward_risk:.1f}"
                                ),
                                "range_minutes": range_minutes,
                                "buffer_ticks": buffer_ticks,
                                "confirmation": confirmation,
                                "risk_fraction": risk_fraction,
                                "reward_risk": reward_risk,
                            }
                        )
    return rules


def confirmation_mask(state, index: np.ndarray, direction: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return np.ones(len(index), dtype=bool)
    mask = direction * state.trade_imb[60][index] >= 0.05
    if mode == "flow_book":
        mask &= direction * state.book_flow[60][index] >= 0.0
    return mask


def simulate_month(rows: np.ndarray, month: int, rules: list[dict]) -> list[dict]:
    state = build_rule_state(rows)
    ts = rows["ts"].astype(np.uint64)
    records = []
    for day in local_days(ts):
        opening = local_ns(day, time(8, 20))
        entry_end_ns = local_ns(day, time(12, 0))
        liquidation_ns = local_ns(day, time(13, 20))
        range_start = int(np.searchsorted(ts, opening, side="left"))
        if range_start >= len(rows):
            continue
        for range_minutes in (15, 30, 60):
            range_end_ns = opening + range_minutes * 60 * NS_SECOND
            range_end = int(np.searchsorted(ts, range_end_ns, side="left"))
            entry_end = int(np.searchsorted(ts, entry_end_ns, side="right") - 1)
            if range_end <= range_start or entry_end <= range_end or range_end >= len(rows):
                continue
            range_index = np.arange(range_start, range_end, dtype=np.int64)
            range_valid = state.valid[range_index]
            if range_valid.sum() < max(60, range_minutes * 30):
                continue
            range_index = range_index[range_valid]
            range_symbol = rows["symbol"][range_index[-1]]
            range_index = range_index[rows["symbol"][range_index] == range_symbol]
            if len(range_index) < max(60, range_minutes * 30):
                continue
            high = float(state.mid[range_index].max())
            low = float(state.mid[range_index].min())
            range_ticks = (high - low) / TICK_USD
            if not 10.0 <= range_ticks <= 500.0:
                continue
            search_index = np.arange(range_end, min(entry_end, int(state.block_end[range_end])) + 1)
            if not len(search_index):
                continue
            for buffer_ticks in (1, 3):
                raw_direction = np.where(
                    state.mid[search_index] >= high + buffer_ticks * TICK_USD,
                    1,
                    np.where(
                        state.mid[search_index] <= low - buffer_ticks * TICK_USD,
                        -1,
                        0,
                    ),
                ).astype(np.int8)
                for confirmation in ("none", "flow", "flow_book"):
                    confirmed = (
                        (raw_direction != 0)
                        & state.valid[search_index]
                        & (rows["symbol"][search_index] == range_symbol)
                        & confirmation_mask(state, search_index, raw_direction, confirmation)
                    )
                    persistent = confirmed & np.r_[False, confirmed[:-1]] & (
                        raw_direction == np.r_[0, raw_direction[:-1]]
                    )
                    hits = np.flatnonzero(persistent)
                    if not len(hits):
                        continue
                    signal = int(search_index[int(hits[0])])
                    entry = signal + 1
                    if entry >= len(rows) or entry > state.block_end[signal] or not state.valid[entry]:
                        continue
                    direction = int(raw_direction[int(hits[0])])
                    entry_price = float(state.ask[entry] if direction > 0 else state.bid[entry])
                    time_exit = int(np.searchsorted(ts, liquidation_ns, side="right") - 1)
                    maximum = min(time_exit, int(state.block_end[entry]))
                    if maximum <= entry:
                        continue
                    path = np.arange(entry, maximum + 1, dtype=np.int64)
                    liquidation = state.bid[path] if direction > 0 else state.ask[path]
                    gross = direction * (liquidation - entry_price)
                    for risk_fraction in (0.25, 0.50):
                        risk_ticks = float(np.clip(range_ticks * risk_fraction, 15.0, 150.0))
                        stop = gross <= -risk_ticks * TICK_USD
                        for reward_risk in (0.0, 1.0, 2.0):
                            target = (
                                np.zeros(len(path), dtype=bool)
                                if reward_risk == 0
                                else gross >= reward_risk * risk_ticks * TICK_USD
                            )
                            hits = np.flatnonzero(stop | target)
                            if len(hits):
                                local_decision = int(hits[0])
                                local_execution = min(local_decision + 1, len(path) - 1)
                                reason = "stop" if stop[local_decision] else "target"
                            else:
                                local_execution = len(path) - 1
                                reason = "time_or_block"
                            exit_index = int(path[local_execution])
                            net = float(gross[local_execution] - COMMISSION_ROUND_TRIP)
                            rule_id = (
                                f"ORB_r{range_minutes}_b{buffer_ticks}_{confirmation}_"
                                f"s{risk_fraction:.2f}_t{reward_risk:.1f}"
                            )
                            records.append(
                                {
                                    "month": month,
                                    "local_day": day.isoformat(),
                                    "rule_id": rule_id,
                                    "direction": direction,
                                    "entry_ts": int(ts[entry]),
                                    "exit_ts": int(ts[exit_index]),
                                    "entry_price": entry_price,
                                    "exit_price": float(liquidation[local_execution]),
                                    "range_ticks": range_ticks,
                                    "risk_ticks": risk_ticks,
                                    "duration_seconds": int(exit_index - entry),
                                    "exit_reason": reason,
                                    "net_pnl_usd": net,
                                }
                            )
    return records


def profit_factor(values: np.ndarray) -> float | None:
    positive = float(values[values > 0].sum())
    negative = float(-values[values < 0].sum())
    return positive / negative if negative > 0 else None


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rules = catalog()
    records = []
    for path in sorted(FEATURES.glob("*.cadence.bin.zst")):
        month = month_from_path(path)
        if month not in TRAIN_MONTHS:
            continue
        month_records = simulate_month(load_cadence(path), month, rules)
        records.extend(month_records)
        print(f"{month}: {len(month_records):,} rule-trades", flush=True)
    ledger = pl.DataFrame(records)
    ledger.write_parquet(OUTPUT / "session_orb_train_ledger.parquet", compression="zstd")
    monthly = (
        ledger.group_by(["rule_id", "month"])
        .agg(pl.len().alias("trades"), pl.col("net_pnl_usd").sum().alias("pnl"))
    )
    rows = []
    for rule_id in ledger["rule_id"].unique().to_list():
        values = ledger.filter(pl.col("rule_id") == rule_id)["net_pnl_usd"].to_numpy()
        by_month = monthly.filter(pl.col("rule_id") == rule_id)
        rows.append(
            {
                "rule_id": rule_id,
                "trades": len(values),
                "total_pnl": float(values.sum()),
                "mean_pnl": float(values.mean()),
                "win_rate": float(np.mean(values > 0)),
                "profit_factor": profit_factor(values),
                "positive_months": int((by_month["pnl"] > 0).sum()),
                "months_traded": by_month.height,
                "worst_month": float(by_month["pnl"].min()),
            }
        )
    summary = pl.DataFrame(rows).sort(
        ["positive_months", "total_pnl"], descending=[True, True]
    )
    summary.write_csv(OUTPUT / "session_orb_train_summary.csv")
    qualified = summary.filter(
        (pl.col("positive_months") >= 6)
        & (pl.col("months_traded") == 8)
        & (pl.col("total_pnl") > 0)
        & (pl.col("trades") >= 80)
        & (pl.col("profit_factor") > 1)
    )
    report = {
        "rules": len(rules),
        "ledger_rows": ledger.height,
        "qualified_rules": qualified.height,
        "qualification": ">=6/8 positive months, all months traded, positive total, >=80 trades, PF>1",
        "top": summary.head(10).to_dicts(),
    }
    (OUTPUT / "session_orb_train_summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

