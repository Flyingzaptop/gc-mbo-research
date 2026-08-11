from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/reports/statistical_confidence.json"
ITERATIONS = 50_000

CANDIDATES = {
    "v2_current_june_july": ROOT
    / "artifacts/models/lstm_seed_sweep_consensus/votes_8_trades.parquet",
    "v2_expanding_walk_forward": ROOT
    / "artifacts/models/walk_forward_lstm_seed_sweep_v1/vote8_exact_trades.parquet",
    "v3_current_wait120": ROOT
    / "artifacts/models/wait120_vote8_v1/current_exact_trades.parquet",
    "v3_expanding_walk_forward_wait120": ROOT
    / "artifacts/models/wait120_vote8_v1/walk_forward_exact_trades.parquet",
}


def profit_factor(values: np.ndarray) -> float | None:
    loss = float(-values[values < 0].sum())
    return float(values[values > 0].sum() / loss) if loss else None


def analyze(values: np.ndarray, timestamps: np.ndarray, seed: int) -> dict:
    values = np.asarray(values, dtype=np.float64)
    timestamps = np.asarray(timestamps, dtype=np.int64)
    if not len(values):
        return {"trades": 0, "net_pnl_usd": 0.0}

    days = timestamps.astype("datetime64[ns]").astype("datetime64[D]")
    unique_days, inverse = np.unique(days, return_inverse=True)
    day_pnl = np.bincount(inverse, weights=values)
    rng = np.random.default_rng(seed)
    sampled = rng.integers(
        0, len(day_pnl), size=(ITERATIONS, len(day_pnl)), endpoint=False
    )
    draws = day_pnl[sampled].sum(axis=1)
    low, median, high = np.quantile(draws, [0.025, 0.5, 0.975])

    best_trade = float(values.max())
    best_day = float(day_pnl.max())
    positive = float(values[values > 0].sum())
    return {
        "trades": int(len(values)),
        "active_trade_days": int(len(unique_days)),
        "positive_active_days": int((day_pnl > 0).sum()),
        "net_pnl_usd": float(values.sum()),
        "win_rate_pct": float((values > 0).mean() * 100),
        "profit_factor": profit_factor(values),
        "largest_winner_usd": best_trade,
        "largest_winner_share_of_gross_profit_pct": (
            float(best_trade / positive * 100) if positive else None
        ),
        "pnl_excluding_largest_winner_usd": float(values.sum() - best_trade),
        "best_active_day_usd": best_day,
        "pnl_excluding_best_active_day_usd": float(values.sum() - best_day),
        "active_day_cluster_bootstrap": {
            "warning": (
                "Post-selection descriptive bootstrap over active trade-days only; "
                "it omits no-signal days and is not a prospective confidence interval."
            ),
            "iterations": ITERATIONS,
            "ci95_low_usd": float(low),
            "median_usd": float(median),
            "ci95_high_usd": float(high),
            "fraction_nonpositive": float(np.mean(draws <= 0)),
        },
    }


def summarize(frame: pl.DataFrame, seed: int) -> dict:
    result = analyze(
        frame["ctrader_net_pnl_usd"].to_numpy(),
        frame["entry_ts"].to_numpy(),
        seed,
    )
    if "split" in frame.columns:
        result["splits"] = {
            split: analyze(
                part["ctrader_net_pnl_usd"].to_numpy(),
                part["entry_ts"].to_numpy(),
                seed + index + 1,
            )
            for index, split in enumerate(
                frame["split"].unique().sort().to_list()
            )
            for part in [frame.filter(pl.col("split") == split)]
        }
    return result


def main() -> None:
    report = {
        "method": (
            "Exact cTrader BID/ASK net PnL at 0.01 lot; fixed frozen trade rows. "
            "Active-day clustered bootstrap and leave-one-contributor diagnostics."
        ),
        "candidates": {
            name: summarize(pl.read_parquet(path).sort("entry_ts"), 14_000 + index)
            for index, (name, path) in enumerate(CANDIDATES.items())
        },
        "interpretation": (
            "Large nonpositive bootstrap mass or negative PnL after removing one best "
            "day/trade means the historical result is too concentrated for live claims."
        ),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
