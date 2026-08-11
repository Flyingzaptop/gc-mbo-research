from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/reports/execution_integrity.json"
RATE_USD_PER_MILLION_PER_SIDE = 25.0
POSITION_UNITS = 1.0
MAX_QUOTE_AGE_MS = 3_000

DATASETS = {
    "v1_current": (
        ROOT / "artifacts/models/high_confidence_v1/exit_60s/ctrader_trades.parquet",
        30.0,
    ),
    "v2_current": (
        ROOT / "artifacts/models/lstm_seed_sweep_consensus/votes_8_trades.parquet",
        30.0,
    ),
    "v2_walk_forward": (
        ROOT / "artifacts/models/walk_forward_lstm_seed_sweep_v1/vote8_exact_trades.parquet",
        30.0,
    ),
    "v3_current": (
        ROOT / "artifacts/models/wait120_vote8_v1/current_exact_trades.parquet",
        120.0,
    ),
    "v3_walk_forward": (
        ROOT / "artifacts/models/wait120_vote8_v1/walk_forward_exact_trades.parquet",
        120.0,
    ),
    "rejected_persistence_wait120": (
        ROOT / "artifacts/models/persistence_wait120_diagnostic/exact/ctrader_trades.parquet",
        120.0,
    ),
    "rejected_all_trade_xgb_current": (
        ROOT / "artifacts/models/minute_boundary_xgb_all_trade_v2_diagnostic/exact_bbo/ctrader_trades.parquet",
        0.0,
    ),
}


def audit(path: Path, minimum_wait_seconds: float) -> dict[str, object]:
    frame = pl.read_parquet(path).sort("entry_ts")
    direction = frame["direction"].to_numpy()
    entry_ts = frame["entry_ts"].to_numpy().astype(np.int64)
    exit_ts = frame["exit_ts"].to_numpy().astype(np.int64)
    entry_px = frame["ctrader_entry_px"].to_numpy()
    exit_px = frame["ctrader_exit_px"].to_numpy()
    entry_bid = frame["ctrader_entry_bid"].to_numpy()
    entry_ask = frame["ctrader_entry_ask"].to_numpy()
    exit_bid = frame["ctrader_exit_bid"].to_numpy()
    exit_ask = frame["ctrader_exit_ask"].to_numpy()
    commission = frame["ctrader_commission_usd"].to_numpy()
    gross = frame["ctrader_gross_pnl_usd"].to_numpy()
    net = frame["ctrader_net_pnl_usd"].to_numpy()
    age_columns = [
        "entry_bid_age_ms",
        "entry_ask_age_ms",
        "exit_bid_age_ms",
        "exit_ask_age_ms",
    ]
    quote_ages = frame.select(age_columns).to_numpy()
    expected_commission = (
        entry_px + exit_px
    ) * POSITION_UNITS * RATE_USD_PER_MILLION_PER_SIDE / 1_000_000.0
    expected_gross = direction * (exit_px - entry_px) * POSITION_UNITS
    checks = {
        "finite_execution_values": bool(
            np.isfinite(
                np.column_stack([entry_px, exit_px, commission, gross, net])
            ).all()
        ),
        "direction_is_valid": bool(np.isin(direction, (-1, 1)).all()),
        "entry_uses_directional_bbo": bool(
            np.array_equal(entry_px, np.where(direction > 0, entry_ask, entry_bid))
        ),
        "exit_uses_directional_bbo": bool(
            np.array_equal(exit_px, np.where(direction > 0, exit_bid, exit_ask))
        ),
        "fixed_60_second_horizon": bool(
            ((exit_ts - entry_ts) == 60_000_000_000).all()
        ),
        "minute_boundary_entries": bool((entry_ts % 60_000_000_000 == 0).all()),
        "one_position_no_overlap": bool(
            len(entry_ts) < 2 or (entry_ts[1:] >= exit_ts[:-1]).all()
        ),
        "quotes_nonnegative_age": bool((quote_ages >= 0).all()),
        "quotes_within_3000ms_guard": bool((quote_ages <= MAX_QUOTE_AGE_MS).all()),
        "commission_recomputes_exactly": bool(
            np.allclose(commission, expected_commission, rtol=0.0, atol=1e-12)
        ),
        "gross_pnl_recomputes_exactly": bool(
            np.allclose(gross, expected_gross, rtol=0.0, atol=1e-12)
        ),
        "net_pnl_recomputes_exactly": bool(
            np.allclose(net, gross - commission, rtol=0.0, atol=1e-12)
        ),
    }
    if "armed_wait_seconds" in frame.columns:
        checks["armed_wait_floor_respected"] = bool(
            (
                frame["armed_wait_seconds"].to_numpy()
                >= minimum_wait_seconds
            ).all()
        )
    return {
        "path": path.relative_to(ROOT).as_posix(),
        "trades": frame.height,
        "net_pnl_usd": float(net.sum()),
        "max_quote_age_ms": int(quote_ages.max()),
        "checks": checks,
        "all_checks_passed": all(checks.values()),
    }


def main() -> None:
    datasets = {
        name: audit(path, minimum_wait_seconds)
        for name, (path, minimum_wait_seconds) in DATASETS.items()
    }
    report = {
        "scope": "historical cTrader exact-BBO executions only; no broker orders",
        "position_lots": 0.01,
        "position_units": POSITION_UNITS,
        "commission_rate_usd_per_million_per_side": (
            RATE_USD_PER_MILLION_PER_SIDE
        ),
        "datasets": datasets,
        "total_trade_rows_checked": sum(item["trades"] for item in datasets.values()),
        "all_checks_passed": all(
            item["all_checks_passed"] for item in datasets.values()
        ),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["all_checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
