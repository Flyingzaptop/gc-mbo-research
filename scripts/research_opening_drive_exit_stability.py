from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import numpy as np
import polars as pl

from gc_mbo.binary import load_cadence
from gc_mbo.rule_strategy import NS_SECOND, TICK_USD, build_rule_state
from gc_mbo.usd_poc import month_from_path


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "artifacts" / "features"
OUTPUT = ROOT / "artifacts" / "reports" / "mbo_rule_discovery"
RULE_ID = "IMP_opening_drive_continue_m100_flow_h60_s0"
FEE = 0.50


def first_persistent(mask: np.ndarray) -> int | None:
    if len(mask) < 2:
        return None
    hits = np.flatnonzero(mask & np.r_[False, mask[:-1]])
    return int(hits[0]) if len(hits) else None


def configs() -> list[dict]:
    output = []
    for minimum, maximum, arm, trail, stop in product(
        (0, 60, 180, 300, 600),
        (30, 60, 90, 120),
        (20, 50, 100),
        (10, 20, 30, 50),
        (0, 100, 200, 300),
    ):
        if trail > arm:
            continue
        output.append(
            {
                "minimum_seconds": minimum,
                "maximum_minutes": maximum,
                "arm_ticks": arm,
                "trail_ticks": trail,
                "stop_ticks": stop,
                "config_id": f"min{minimum}_h{maximum}_a{arm}_t{trail}_s{stop}",
            }
        )
    return output


def profit_factor(values: np.ndarray) -> float | None:
    positive = float(values[values > 0].sum())
    negative = float(-values[values < 0].sum())
    return positive / negative if negative > 0 else None


def simulate_split(split: str) -> pl.DataFrame:
    source = pl.read_parquet(OUTPUT / f"session_impulse_{split}_ledger.parquet").filter(
        pl.col("rule_id") == RULE_ID
    )
    records: list[dict] = []
    catalog = configs()
    for month in source["month"].unique().sort().to_list():
        cadence = next(
            path
            for path in FEATURES.glob("*.cadence.bin.zst")
            if month_from_path(path) == month
        )
        rows = load_cadence(cadence)
        state = build_rule_state(rows)
        ts = rows["ts"].astype(np.uint64)
        for trade in source.filter(pl.col("month") == month).iter_rows(named=True):
            entry = int(np.searchsorted(ts, int(trade["entry_ts"]), side="left"))
            if entry >= len(rows) or int(ts[entry]) != int(trade["entry_ts"]):
                raise RuntimeError(f"missing cadence entry {trade['entry_ts']}")
            direction = int(trade["direction"])
            entry_price = float(state.ask[entry] if direction > 0 else state.bid[entry])
            for config in catalog:
                maximum = min(
                    int(state.block_end[entry]),
                    int(
                        np.searchsorted(
                            ts,
                            int(ts[entry])
                            + config["maximum_minutes"] * 60 * NS_SECOND,
                            side="left",
                        )
                    ),
                )
                if maximum <= entry:
                    continue
                path = np.arange(entry, maximum + 1, dtype=np.int64)
                liquidation = state.bid[path] if direction > 0 else state.ask[path]
                gross = direction * (liquidation - entry_price)
                elapsed = ts[path].astype(np.int64) - int(ts[entry])
                best = np.maximum.accumulate(gross)
                trail_mask = (
                    (elapsed >= config["minimum_seconds"] * NS_SECOND)
                    & (best >= config["arm_ticks"] * TICK_USD)
                    & (best - gross >= config["trail_ticks"] * TICK_USD)
                )
                trail_hit = first_persistent(trail_mask)
                if config["stop_ticks"]:
                    stop_hits = np.flatnonzero(
                        gross <= -config["stop_ticks"] * TICK_USD
                    )
                    stop_hit = int(stop_hits[0]) if len(stop_hits) else None
                else:
                    stop_hit = None
                candidates = [
                    (index, reason)
                    for index, reason in (
                        (trail_hit, "profit_trail"),
                        (stop_hit, "catastrophic_stop"),
                    )
                    if index is not None
                ]
                if candidates:
                    decision, reason = min(candidates)
                    execution = min(decision + 1, len(path) - 1)
                else:
                    execution = len(path) - 1
                    reason = "time_or_block"
                records.append(
                    {
                        **config,
                        "split": split,
                        "month": month,
                        "local_day": trade["local_day"],
                        "direction": direction,
                        "move_ticks": float(trade["move_ticks"]),
                        "duration_seconds": int(path[execution] - entry),
                        "exit_reason": reason,
                        "net_pnl_usd": float(gross[execution] - FEE),
                        "mae_usd": float(np.min(gross[: execution + 1]) - FEE),
                        "mfe_usd": float(np.max(gross[: execution + 1]) - FEE),
                    }
                )
        print(f"{split} {month}: complete", flush=True)
    return pl.DataFrame(records)


def summarize(ledger: pl.DataFrame) -> pl.DataFrame:
    rows = []
    monthly = ledger.group_by(["config_id", "month"]).agg(
        pl.col("net_pnl_usd").sum().alias("monthly_pnl")
    )
    for config_id in ledger["config_id"].unique().to_list():
        selected = ledger.filter(pl.col("config_id") == config_id)
        pnl = selected["net_pnl_usd"].to_numpy()
        by_month = monthly.filter(pl.col("config_id") == config_id)
        first = selected.row(0, named=True)
        rows.append(
            {
                "config_id": config_id,
                "minimum_seconds": first["minimum_seconds"],
                "maximum_minutes": first["maximum_minutes"],
                "arm_ticks": first["arm_ticks"],
                "trail_ticks": first["trail_ticks"],
                "stop_ticks": first["stop_ticks"],
                "trades": len(pnl),
                "total_pnl_usd": float(pnl.sum()),
                "mean_pnl_usd": float(pnl.mean()),
                "win_rate": float(np.mean(pnl > 0)),
                "profit_factor": profit_factor(pnl),
                "positive_months": int((by_month["monthly_pnl"] > 0).sum()),
                "months": by_month.height,
                "worst_month_usd": float(by_month["monthly_pnl"].min()),
                "worst_trade_usd": float(pnl.min()),
                "median_duration_seconds": float(selected["duration_seconds"].median()),
            }
        )
    return pl.DataFrame(rows).sort(
        ["positive_months", "total_pnl_usd"], descending=[True, True]
    )


def main() -> None:
    train = simulate_split("train")
    train.write_parquet(
        OUTPUT / "opening_drive_exit_stability_train_ledger.parquet",
        compression="zstd",
    )
    summary = summarize(train)
    summary.write_csv(OUTPUT / "opening_drive_exit_stability_train_summary.csv")
    baseline = summary.filter(pl.col("config_id") == "min300_h60_a50_t30_s0")
    report = {
        "configurations": summary.height,
        "baseline": baseline.to_dicts(),
        "robust_count": summary.filter(
            (pl.col("positive_months") >= 6)
            & (pl.col("profit_factor") > 1)
            & (pl.col("total_pnl_usd") > 0)
        ).height,
        "top": summary.head(20).to_dicts(),
    }
    (OUTPUT / "opening_drive_exit_stability_train_summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
