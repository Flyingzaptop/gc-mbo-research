from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from gc_mbo.ctrader_costs import usd_per_million_round_trip_commission


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts" / "reports" / "policy_robustness.json"
POLICIES = {
    "xgb_all_directions": ROOT
    / "artifacts/models/minute_boundary_xgb_v4/final_policy/ctrader_trades.parquet",
    "xgb_long_only": ROOT / "artifacts/models/long_only_xgb_v1/ctrader_trades.parquet",
    "strict_consensus": ROOT / "artifacts/models/high_confidence_v1/ctrader_trades.parquet",
    "xgb_long_only_60s": ROOT
    / "artifacts/models/long_only_xgb_v1/exit_60s/ctrader_trades.parquet",
    "strict_consensus_60s": ROOT
    / "artifacts/models/high_confidence_v1/exit_60s/ctrader_trades.parquet",
    "xgb_long_only_wait30_60s": ROOT
    / "artifacts/models/long_only_wait30_xgb_v1/exit_60s/ctrader_trades.parquet",
    "xgb_plus_2of3_lstm_60s": ROOT
    / "artifacts/models/lstm_vote2_xgb_v1/exit_60s/ctrader_trades.parquet",
    "strict_8of8_lstm_60s": ROOT
    / "artifacts/models/lstm_seed_sweep_consensus/votes_8_trades.parquet",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def quantiles(values: np.ndarray) -> dict[str, float]:
    q = np.quantile(values, [0.0, 0.25, 0.5, 0.75, 0.9, 1.0])
    return dict(zip(("min", "p25", "median", "p75", "p90", "max"), map(float, q)))


def bootstrap_total(values: np.ndarray, rng: np.random.Generator) -> dict[str, float]:
    draws = values[rng.integers(0, len(values), size=(100_000, len(values)))].sum(axis=1)
    low, median, high = np.quantile(draws, [0.025, 0.5, 0.975])
    return {
        "descriptive_ci95_low_usd": float(low),
        "median_usd": float(median),
        "descriptive_ci95_high_usd": float(high),
        "fraction_nonpositive": float(np.mean(draws <= 0.0)),
    }


def analyze(name: str, path: Path, seed: int) -> dict:
    frame = pl.read_parquet(path).sort("entry_ts")
    pnl = frame["ctrader_net_pnl_usd"].to_numpy().astype(np.float64)
    entries = frame["entry_ts"].to_numpy().astype(np.int64)
    exits = frame["exit_ts"].to_numpy().astype(np.int64)
    if not np.isfinite(pnl).all():
        raise ValueError(f"{name}: non-finite PnL")
    if np.any(exits <= entries):
        raise ValueError(f"{name}: invalid trade duration")
    if np.any(entries[1:] < exits[:-1]):
        raise ValueError(f"{name}: overlapping positions")
    direction = frame["direction"].to_numpy()
    expected_entry = np.where(
        direction > 0,
        frame["ctrader_entry_ask"].to_numpy(),
        frame["ctrader_entry_bid"].to_numpy(),
    )
    expected_exit = np.where(
        direction > 0,
        frame["ctrader_exit_bid"].to_numpy(),
        frame["ctrader_exit_ask"].to_numpy(),
    )
    expected_gross = direction * (expected_exit - expected_entry)
    expected_commission = usd_per_million_round_trip_commission(
        expected_entry,
        expected_exit,
        quantity_units=1.0,
        rate_usd_per_million=25.0,
    )
    stored_commission = frame["ctrader_commission_usd"].to_numpy()
    expected_net = expected_gross - expected_commission
    if not np.allclose(frame["ctrader_entry_px"].to_numpy(), expected_entry):
        raise ValueError(f"{name}: wrong entry BBO side")
    if not np.allclose(frame["ctrader_exit_px"].to_numpy(), expected_exit):
        raise ValueError(f"{name}: wrong exit BBO side")
    if not np.allclose(stored_commission, expected_commission):
        raise ValueError(f"{name}: inconsistent cTrader commission")
    if not np.allclose(pnl, expected_net):
        raise ValueError(f"{name}: inconsistent exact PnL")
    for column in (
        "entry_bid_age_ms",
        "entry_ask_age_ms",
        "exit_bid_age_ms",
        "exit_ask_age_ms",
    ):
        if np.any(frame[column].to_numpy() < 0):
            raise ValueError(f"{name}: quote from the future or missing quote")
    if np.any(frame["ctrader_entry_spread"].to_numpy() <= 0) or np.any(
        frame["ctrader_exit_spread"].to_numpy() <= 0
    ):
        raise ValueError(f"{name}: invalid historical spread")

    dated = frame.with_columns(
        pl.from_epoch("entry_ts", time_unit="ns").dt.date().alias("day"),
        pl.from_epoch("entry_ts", time_unit="ns").dt.strftime("%G-W%V").alias("week"),
    )
    daily = dated.group_by("day").agg(pl.col("ctrader_net_pnl_usd").sum()).sort("day")
    weekly = dated.group_by("week").agg(pl.col("ctrader_net_pnl_usd").sum()).sort("week")
    day_pnl = daily["ctrader_net_pnl_usd"].to_numpy().astype(np.float64)
    week_pnl = weekly["ctrader_net_pnl_usd"].to_numpy().astype(np.float64)
    rng = np.random.default_rng(seed)
    ages = frame.select(
        pl.max_horizontal(
            "entry_bid_age_ms", "entry_ask_age_ms", "exit_bid_age_ms", "exit_ask_age_ms"
        ).alias("max_age")
    )["max_age"].to_numpy()
    result = {
        "artifact": str(path.relative_to(ROOT)),
        "sha256": sha256(path),
        "trades": frame.height,
        "net_pnl_usd": float(pnl.sum()),
        "positive_days": int((day_pnl > 0).sum()),
        "calendar_days_with_trades": len(day_pnl),
        "positive_weeks": int((week_pnl > 0).sum()),
        "calendar_weeks_with_trades": len(week_pnl),
        "largest_winning_trade_usd": float(pnl.max()),
        "largest_trade_share_of_total_pct": float(pnl.max() / pnl.sum() * 100),
        "largest_winning_week_usd": float(week_pnl.max()),
        "largest_week_share_of_total_pct": float(week_pnl.max() / pnl.sum() * 100),
        "pnl_excluding_best_week_usd": float(pnl.sum() - week_pnl.max()),
        "trade_bootstrap": bootstrap_total(pnl, rng),
        "week_bootstrap": bootstrap_total(week_pnl, rng),
        "armed_wait_seconds": quantiles(frame["armed_wait_seconds"].to_numpy()),
        "retrace_ticks": quantiles(frame["retrace_ticks"].to_numpy()),
        "quote_age_ms": quantiles(ages),
        "all_durations_seconds": sorted(
            set(((exits - entries) / 1_000_000_000).astype(float).tolist())
        ),
        "directions": {
            str(direction): int(count)
            for direction, count in frame.group_by("direction").len().iter_rows()
        },
        "missing_values": int(frame.null_count().sum_horizontal().item()),
        "overlapping_positions": 0,
        "execution_side_and_pnl_formula_verified": True,
        "exact_commission_formula_verified": True,
        "asof_quote_age_and_positive_spread_verified": True,
    }
    return result


def main() -> None:
    report = {
        "warning": (
            "Bootstrap intervals are descriptive only: policy selection inspected June/July, "
            "and trade/week observations are not guaranteed independent."
        ),
        "policies": {
            name: analyze(name, path, 20260806 + index)
            for index, (name, path) in enumerate(POLICIES.items())
        },
    }
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
