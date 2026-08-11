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


def local_ns(day: date, clock: time) -> int:
    return int(datetime.combine(day, clock, NEW_YORK).timestamp() * 1e9)


def days(ts: np.ndarray) -> list[date]:
    first = datetime.fromtimestamp(int(ts[0]) / 1e9, timezone.utc).astimezone(NEW_YORK).date()
    last = datetime.fromtimestamp(int(ts[-1]) / 1e9, timezone.utc).astimezone(NEW_YORK).date()
    output = []
    while first <= last:
        if first.weekday() < 5:
            output.append(first)
        first += timedelta(days=1)
    return output


def first_valid(state, start: int, limit: int = 300) -> int | None:
    end = min(start + limit, len(state.mid))
    hits = np.flatnonzero(state.valid[start:end])
    return start + int(hits[0]) if len(hits) else None


def first_persistent(mask: np.ndarray, minimum_local: int) -> int | None:
    persistent = mask & np.r_[False, mask[:-1]]
    hits = np.flatnonzero(persistent & (np.arange(len(mask)) >= minimum_local))
    return int(hits[0]) if len(hits) else None


def exit_catalog() -> list[dict]:
    configs = []
    for maximum in (30, 60, 90, 120, 180):
        configs.append({"id": f"time_{maximum}", "kind": "time", "maximum": maximum})
    for maximum in (60, 180):
        for threshold in (0.0, -0.05, -0.10):
            configs.append(
                {"id": f"flow_{threshold:.2f}_h{maximum}", "kind": "flow", "maximum": maximum, "threshold": threshold}
            )
        for threshold in (0.0, -10.0, -20.0):
            configs.append(
                {"id": f"momentum_{threshold:.0f}_h{maximum}", "kind": "momentum", "maximum": maximum, "threshold": threshold}
            )
        for arm in (20.0, 50.0, 100.0):
            for trail in (10.0, 20.0, 30.0, 50.0):
                if trail > arm:
                    continue
                configs.append(
                    {"id": f"trail_a{int(arm)}_t{int(trail)}_h{maximum}", "kind": "trail", "maximum": maximum, "arm": arm, "trail": trail}
                )
    return configs


def simulate_month(rows: np.ndarray, month: int, entry_threshold_ticks: float = 100.0) -> list[dict]:
    state = build_rule_state(rows)
    ts = rows["ts"].astype(np.uint64)
    configs = exit_catalog()
    records = []
    for day in days(ts):
        reference = first_valid(state, int(np.searchsorted(ts, local_ns(day, time(8, 20)), side="left")))
        signal = first_valid(state, int(np.searchsorted(ts, local_ns(day, time(9, 20)), side="left")))
        if reference is None or signal is None or signal > state.block_end[reference]:
            continue
        move_ticks = (state.mid[signal] - state.mid[reference]) / TICK_USD
        if abs(move_ticks) < entry_threshold_ticks:
            continue
        direction = int(np.sign(move_ticks))
        if direction * state.trade_imb[60][signal] < 0.05:
            continue
        entry = signal + 1
        if entry >= len(rows) or entry > state.block_end[signal] or not state.valid[entry]:
            continue
        entry_price = float(state.ask[entry] if direction > 0 else state.bid[entry])
        for config in configs:
            maximum = min(
                int(state.block_end[entry]),
                int(np.searchsorted(ts, int(ts[entry]) + config["maximum"] * 60 * NS_SECOND, side="left")),
            )
            if maximum <= entry:
                continue
            path = np.arange(entry, maximum + 1, dtype=np.int64)
            liquidation = state.bid[path] if direction > 0 else state.ask[path]
            gross = direction * (liquidation - entry_price)
            local_exit = None
            reason = "time_or_block"
            minimum_local = min(300, len(path) - 1)
            if config["kind"] == "flow":
                mask = direction * state.trade_imb[60][path] <= config["threshold"]
                local_exit = first_persistent(mask, minimum_local)
                reason = "flow_reversal"
            elif config["kind"] == "momentum":
                mask = direction * state.momentum[60][path] <= config["threshold"]
                local_exit = first_persistent(mask, minimum_local)
                reason = "momentum_reversal"
            elif config["kind"] == "trail":
                best = np.maximum.accumulate(gross)
                mask = (best >= config["arm"] * TICK_USD) & (
                    best - gross >= config["trail"] * TICK_USD
                )
                local_exit = first_persistent(mask, minimum_local)
                reason = "profit_trail"
            if local_exit is None:
                execution = len(path) - 1
                reason = "time_or_block"
            else:
                execution = min(local_exit + 1, len(path) - 1)
            records.append(
                {
                    "month": month,
                    "local_day": day.isoformat(),
                    "exit_id": config["id"],
                    "direction": direction,
                    "move_ticks": move_ticks,
                    "entry_ts": int(ts[entry]),
                    "exit_ts": int(ts[int(path[execution])]),
                    "duration_seconds": int(path[execution] - entry),
                    "exit_reason": reason,
                    "net_pnl_usd": float(gross[execution] - FEE),
                    "mae_usd": float(np.min(gross[: execution + 1] - FEE)),
                    "mfe_usd": float(np.max(gross[: execution + 1] - FEE)),
                }
            )
    return records


def pf(values: np.ndarray) -> float | None:
    positive = float(values[values > 0].sum())
    negative = float(-values[values < 0].sum())
    return positive / negative if negative > 0 else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--month", type=int, action="append")
    parser.add_argument("--output-prefix", default="opening_drive_exits_train")
    parser.add_argument("--entry-threshold", type=float, default=100.0)
    args = parser.parse_args()
    selected = tuple(args.month) if args.month else TRAIN_MONTHS
    records = []
    for path in sorted(FEATURES.glob("*.cadence.bin.zst")):
        month = month_from_path(path)
        if month not in selected:
            continue
        part = simulate_month(load_cadence(path), month, args.entry_threshold)
        records.extend(part)
        print(f"{month}: {len(part)} exit-trades", flush=True)
    ledger = pl.DataFrame(records)
    ledger.write_parquet(OUTPUT / f"{args.output_prefix}_ledger.parquet", compression="zstd")
    monthly = ledger.group_by(["exit_id", "month"]).agg(pl.col("net_pnl_usd").sum().alias("pnl"))
    summary_rows = []
    for exit_id in ledger["exit_id"].unique().to_list():
        values = ledger.filter(pl.col("exit_id") == exit_id)["net_pnl_usd"].to_numpy()
        by_month = monthly.filter(pl.col("exit_id") == exit_id)
        summary_rows.append(
            {
                "exit_id": exit_id,
                "trades": len(values),
                "total_pnl": float(values.sum()),
                "mean_pnl": float(values.mean()),
                "profit_factor": pf(values),
                "positive_months": int((by_month["pnl"] > 0).sum()),
                "worst_month": float(by_month["pnl"].min()),
            }
        )
    summary = pl.DataFrame(summary_rows).sort(["positive_months", "total_pnl"], descending=True)
    summary.write_csv(OUTPUT / f"{args.output_prefix}_summary.csv")
    report = {"exit_rules": len(exit_catalog()), "top": summary.head(15).to_dicts()}
    (OUTPUT / f"{args.output_prefix}_summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
