from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from gc_mbo.binary import load_cadence
from gc_mbo.rule_strategy import build_rule_state, simulate_rule, summarize_trades
from gc_mbo.usd_poc import month_from_path


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "artifacts" / "features"
OUTPUT = ROOT / "artifacts" / "reports" / "mbo_rule_discovery"
TRAIN_MONTHS = tuple(range(202510, 202513)) + tuple(range(202601, 202606))
VALIDATION_MONTHS = (202606,)
TEST_MONTHS = (202607,)


def base_exit(stop_multiple: float, flow_reversal: float) -> dict[str, Any]:
    return {
        "stop_floor_ticks": 8.0,
        "stop_cap_ticks": 30.0,
        "stop_volatility_multiple": stop_multiple,
        "flow_reversal": flow_reversal,
        "micro_reversal": 0.0,
        "minimum_hold_seconds": 3,
        "maximum_hold_seconds": 3_600,
        "cooldown_seconds": 10,
    }


def catalog() -> list[dict[str, Any]]:
    rules: list[dict[str, Any]] = []

    continuation_entries = [
        (15, 60, 0.55, 1.25, 0.10, 0.15, 0.00, 10.0),
        (15, 60, 0.70, 1.50, 0.20, 0.25, 0.10, 8.0),
        (15, 120, 0.60, 1.75, 0.15, 0.20, 0.10, 10.0),
        (30, 60, 0.50, 1.25, 0.10, 0.15, 0.00, 10.0),
        (30, 120, 0.60, 1.50, 0.15, 0.20, 0.10, 8.0),
        (30, 300, 0.70, 1.75, 0.20, 0.25, 0.15, 10.0),
    ]
    for number, values in enumerate(continuation_entries, 1):
        window, breakout, trade, shock, queue, micro, book, spread = values
        for stop_number, (stop, reversal) in enumerate(((1.5, 0.15), (2.5, 0.25)), 1):
            rules.append(
                {
                    "id": f"FB{number:02d}E{stop_number}",
                    "family": "flow_breakout",
                    "entry": {
                        "window": window,
                        "breakout_window": breakout,
                        "trade_imbalance": trade,
                        "volume_shock": shock,
                        "queue_imbalance": queue,
                        "micro_signal": micro,
                        "book_flow": book,
                        "max_spread_ticks": spread,
                        "persistence_seconds": 2,
                    },
                    "exit": base_exit(stop, reversal),
                }
            )

    absorption_entries = [
        (15, 60, 0.55, 1.25, 1.0, 0.05, 0.10, -0.10, 10.0),
        (15, 120, 0.65, 1.50, 2.0, 0.10, 0.15, 0.00, 8.0),
        (30, 120, 0.50, 1.25, 1.0, 0.05, 0.10, -0.10, 10.0),
        (30, 120, 0.60, 1.50, 2.0, 0.10, 0.15, 0.00, 8.0),
        (30, 300, 0.70, 1.75, 3.0, 0.15, 0.20, 0.05, 10.0),
    ]
    for number, values in enumerate(absorption_entries, 1):
        window, extreme, trade, shock, retrace, queue, micro, book, spread = values
        for stop_number, (stop, reversal) in enumerate(((1.5, 0.15), (2.5, 0.25)), 1):
            rules.append(
                {
                    "id": f"AR{number:02d}E{stop_number}",
                    "family": "absorption_reversal",
                    "entry": {
                        "window": window,
                        "extreme_window": extreme,
                        "trade_imbalance": trade,
                        "volume_shock": shock,
                        "retrace_ticks": retrace,
                        "queue_imbalance": queue,
                        "micro_signal": micro,
                        "book_flow": book,
                        "max_spread_ticks": spread,
                        "persistence_seconds": 2,
                    },
                    "exit": base_exit(stop, reversal),
                }
            )

    failed_entries = [
        (60, 1.0, 0.20, 0.05, 0.10, 10.0),
        (60, 2.0, 0.30, 0.10, 0.15, 8.0),
        (120, 1.0, 0.20, 0.05, 0.10, 10.0),
        (120, 2.0, 0.30, 0.10, 0.15, 8.0),
        (300, 2.0, 0.30, 0.10, 0.15, 10.0),
        (300, 3.0, 0.40, 0.15, 0.20, 8.0),
    ]
    for number, values in enumerate(failed_entries, 1):
        extreme, retrace, trade, queue, micro, spread = values
        for stop_number, (stop, reversal) in enumerate(((1.5, 0.15), (2.5, 0.25)), 1):
            rules.append(
                {
                    "id": f"FR{number:02d}E{stop_number}",
                    "family": "failed_breakout",
                    "entry": {
                        "extreme_window": extreme,
                        "retrace_ticks": retrace,
                        "trade_imbalance": trade,
                        "queue_imbalance": queue,
                        "micro_signal": micro,
                        "max_spread_ticks": spread,
                        "persistence_seconds": 2,
                    },
                    "exit": base_exit(stop, reversal),
                }
            )

    vacuum_entries = [
        (0.65, 0.90, 0.20, 0.10, 0.20, 0.15, 1.0, 30, 10.0),
        (0.50, 0.90, 0.30, 0.15, 0.30, 0.20, 1.0, 60, 8.0),
        (0.35, 1.00, 0.40, 0.20, 0.40, 0.30, 2.0, 60, 8.0),
        (0.50, 1.10, 0.30, 0.15, 0.30, 0.20, 2.0, 120, 10.0),
    ]
    for number, values in enumerate(vacuum_entries, 1):
        vacuum, support, queue, micro, trade, cancel, momentum, breakout, spread = values
        for stop_number, (stop, reversal) in enumerate(((1.5, 0.15), (2.5, 0.25)), 1):
            rules.append(
                {
                    "id": f"LV{number:02d}E{stop_number}",
                    "family": "liquidity_vacuum",
                    "entry": {
                        "vacuum_ratio": vacuum,
                        "support_ratio": support,
                        "queue_imbalance": queue,
                        "micro_signal": micro,
                        "trade_imbalance": trade,
                        "cancel_flow": cancel,
                        "momentum_ticks": momentum,
                        "breakout_window": breakout,
                        "max_spread_ticks": spread,
                        "persistence_seconds": 2,
                    },
                    "exit": base_exit(stop, reversal),
                }
            )
    return rules


def intraday_trend_catalog() -> list[dict[str, Any]]:
    rules: list[dict[str, Any]] = []

    donchian_entries = [
        (300, 1.0, 0.00, -0.10, 0.80, 0.65, 0.0, 10.0),
        (300, 1.0, 0.10, 0.00, 1.00, 0.70, 1.0, 8.0),
        (900, 1.0, 0.00, -0.10, 0.80, 0.65, 0.0, 10.0),
        (900, 1.0, 0.10, 0.00, 1.00, 0.70, 2.0, 8.0),
        (1_800, 1.0, 0.00, -0.10, 0.80, 0.65, 0.0, 10.0),
        (1_800, 1.0, 0.10, 0.00, 1.00, 0.70, 3.0, 8.0),
    ]
    for number, values in enumerate(donchian_entries, 1):
        window, breakout, trade, book, shock, efficiency, trend, spread = values
        for exit_number, (trail, flow_reversal) in enumerate(
            ((0.35, 0.20), (0.60, 0.20), (0.35, 2.00), (0.60, 2.00)), 1
        ):
            rules.append(
                {
                    "id": f"DC{number:02d}E{exit_number}",
                    "family": "donchian_flow",
                    "entry": {
                        "breakout_window": window,
                        "breakout_ticks": breakout,
                        "trade_imbalance": trade,
                        "book_flow": book,
                        "volume_shock": shock,
                        "range_efficiency": efficiency,
                        "slow_trend_ticks": trend,
                        "max_spread_ticks": spread,
                        "persistence_seconds": 1,
                    },
                    "exit": {
                        "stop_floor_ticks": 15.0,
                        "stop_cap_ticks": 100.0,
                        "stop_volatility_multiple": 0.60,
                        "risk_source": "range300",
                        "flow_reversal": flow_reversal,
                        "flow_window": 60,
                        "micro_reversal": 0.0,
                        "trailing_range_multiple": trail,
                        "trailing_floor_ticks": 12.0,
                        "trailing_arm_ticks": 15.0,
                        "minimum_hold_seconds": 15,
                        "maximum_hold_seconds": 14_400,
                        "cooldown_seconds": 60,
                    },
                }
            )

    ema_entries = [
        (60, 900, 5.0, 5.0, 0.00, 0.00, 10.0),
        (60, 900, 10.0, 10.0, 0.10, 0.10, 8.0),
        (300, 1_800, 10.0, 10.0, 0.00, 0.00, 10.0),
        (300, 1_800, 20.0, 20.0, 0.10, 0.10, 8.0),
    ]
    for number, values in enumerate(ema_entries, 1):
        fast, slow, separation, momentum, trade, micro, spread = values
        for exit_number, (trail, flow_reversal) in enumerate(
            ((0.35, 0.20), (0.60, 0.20), (0.35, 2.00), (0.60, 2.00)), 1
        ):
            rules.append(
                {
                    "id": f"EP{number:02d}E{exit_number}",
                    "family": "ema_pullback",
                    "entry": {
                        "fast_span": fast,
                        "slow_span": slow,
                        "minimum_separation_ticks": separation,
                        "momentum_300_ticks": momentum,
                        "trade_imbalance": trade,
                        "micro_signal": micro,
                        "max_spread_ticks": spread,
                        "persistence_seconds": 1,
                    },
                    "exit": {
                        "stop_floor_ticks": 15.0,
                        "stop_cap_ticks": 100.0,
                        "stop_volatility_multiple": 0.60,
                        "risk_source": "range300",
                        "flow_reversal": flow_reversal,
                        "flow_window": 60,
                        "micro_reversal": 0.0,
                        "trailing_range_multiple": trail,
                        "trailing_floor_ticks": 12.0,
                        "trailing_arm_ticks": 15.0,
                        "ema_exit_fast": fast,
                        "ema_exit_slow": slow,
                        "minimum_hold_seconds": 15,
                        "maximum_hold_seconds": 14_400,
                        "cooldown_seconds": 60,
                    },
                }
            )

    compression_entries = [
        (300, 1_800, 0.30, 1.0, 0.00, -0.10, 0.80, 10.0),
        (300, 1_800, 0.40, 1.0, 0.10, 0.00, 1.00, 8.0),
        (900, 3_600, 0.35, 1.0, 0.00, -0.10, 0.80, 10.0),
        (900, 3_600, 0.45, 1.0, 0.10, 0.00, 1.00, 8.0),
    ]
    for number, values in enumerate(compression_entries, 1):
        window, regime, ratio, breakout, trade, book, shock, spread = values
        for exit_number, (trail, flow_reversal) in enumerate(
            ((0.35, 0.20), (0.60, 0.20), (0.35, 2.00), (0.60, 2.00)), 1
        ):
            rules.append(
                {
                    "id": f"CB{number:02d}E{exit_number}",
                    "family": "compression_breakout",
                    "entry": {
                        "compression_window": window,
                        "regime_window": regime,
                        "maximum_range_ratio": ratio,
                        "breakout_ticks": breakout,
                        "trade_imbalance": trade,
                        "book_flow": book,
                        "volume_shock": shock,
                        "max_spread_ticks": spread,
                        "persistence_seconds": 1,
                    },
                    "exit": {
                        "stop_floor_ticks": 15.0,
                        "stop_cap_ticks": 100.0,
                        "stop_volatility_multiple": 0.60,
                        "risk_source": "range300",
                        "flow_reversal": flow_reversal,
                        "flow_window": 60,
                        "micro_reversal": 0.0,
                        "trailing_range_multiple": trail,
                        "trailing_floor_ticks": 12.0,
                        "trailing_arm_ticks": 15.0,
                        "minimum_hold_seconds": 15,
                        "maximum_hold_seconds": 14_400,
                        "cooldown_seconds": 60,
                    },
                }
            )
    return rules


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("train", "validation", "test"), default="train")
    parser.add_argument("--rule-id", action="append")
    parser.add_argument("--catalog", choices=("micro", "trend", "all"), default="all")
    return parser.parse_args()


def months_for_phase(phase: str) -> tuple[int, ...]:
    return {"train": TRAIN_MONTHS, "validation": VALIDATION_MONTHS, "test": TEST_MONTHS}[phase]


def metrics_for_rule(frame: pl.DataFrame) -> dict[str, Any]:
    overall = summarize_trades(frame)
    monthly: dict[str, Any] = {}
    if not frame.is_empty():
        for month in sorted(frame["month"].unique().to_list()):
            monthly[str(month)] = summarize_trades(frame.filter(pl.col("month") == month))
    positive_months = sum(item.get("total_pnl_usd", 0) > 0 for item in monthly.values())
    monthly_pnl = [item.get("total_pnl_usd", 0.0) for item in monthly.values()]
    return {
        "overall": overall,
        "monthly": monthly,
        "positive_months": positive_months,
        "months": len(monthly),
        "median_monthly_pnl_usd": float(np.median(monthly_pnl)) if monthly_pnl else 0.0,
        "worst_monthly_pnl_usd": float(np.min(monthly_pnl)) if monthly_pnl else 0.0,
    }


def ranking_score(item: dict[str, Any]) -> tuple[float, ...]:
    overall = item["metrics"]["overall"]
    pf = overall.get("profit_factor") or 0.0
    return (
        float(item["metrics"]["positive_months"]),
        float(item["metrics"]["median_monthly_pnl_usd"]),
        float(pf),
        float(overall.get("total_pnl_usd", 0.0)),
    )


def main() -> None:
    args = parse_args()
    micro_rules = catalog()
    trend_rules = intraday_trend_catalog()
    rules = {"micro": micro_rules, "trend": trend_rules, "all": micro_rules + trend_rules}[args.catalog]
    if args.rule_id:
        wanted = set(args.rule_id)
        rules = [rule for rule in rules if rule["id"] in wanted]
        missing = wanted - {rule["id"] for rule in rules}
        if missing:
            raise ValueError(f"Unknown rule ids: {sorted(missing)}")
    months = months_for_phase(args.phase)
    ledgers: dict[str, list[pl.DataFrame]] = {rule["id"]: [] for rule in rules}
    for path in sorted(FEATURES.glob("*.cadence.bin.zst")):
        month = month_from_path(path)
        if month not in months:
            continue
        rows = load_cadence(path)
        state = build_rule_state(rows)
        for rule in rules:
            ledger = simulate_rule(state, rule)
            if not ledger.is_empty():
                ledger = ledger.with_columns(pl.lit(month).alias("month"), pl.lit(args.phase).alias("split"))
                ledgers[rule["id"]].append(ledger)
        print(json.dumps({"phase": args.phase, "month": month, "rows": len(rows)}), flush=True)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for rule in rules:
        parts = ledgers[rule["id"]]
        frame = pl.concat(parts, how="vertical_relaxed") if parts else pl.DataFrame()
        if not frame.is_empty():
            frame.write_parquet(OUTPUT / f"{args.phase}_{rule['id']}.parquet", compression="zstd")
        results.append({"rule": rule, "metrics": metrics_for_rule(frame)})
    results.sort(key=ranking_score, reverse=True)
    payload = {
        "phase": args.phase,
        "months": list(months),
        "commission_per_side_usd": 0.25,
        "position_oz": 1.0,
        "execution": "signal from completed second; entry/exit at next cadence BBO; one position per rule",
        "catalog_sha256": hashlib.sha256(json.dumps(rules, sort_keys=True).encode()).hexdigest(),
        "results": results,
    }
    output = OUTPUT / f"{args.phase}_metrics.json"
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), "top": [{"id": x["rule"]["id"], **x["metrics"]} for x in results[:10]]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
