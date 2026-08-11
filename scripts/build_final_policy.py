from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from gc_mbo.backtest import keep_non_overlapping_positions


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "artifacts" / "models" / "minute_boundary_xgb_v4"
OUTPUT = MODEL / "final_policy"


def hour_filter(frame: pl.DataFrame) -> pl.DataFrame:
    eligible = frame.filter(
        pl.from_epoch("entry_ts", time_unit="ns").dt.hour().is_between(0, 15)
    ).sort("entry_ts")
    return keep_non_overlapping_positions(eligible)


def metrics(frame: pl.DataFrame) -> dict:
    pnl = frame["ctrader_net_pnl_usd"].to_numpy().astype(np.float64)
    path = 1_000.0 + np.cumsum(pnl)
    peaks = np.maximum.accumulate(np.r_[1_000.0, path])[:-1]
    drawdown = np.maximum((peaks - path) / peaks, 0)
    positive = float(pnl[pnl > 0].sum())
    negative = float(-pnl[pnl < 0].sum())
    return {
        "trades": int(len(pnl)),
        "net_pnl_usd": float(pnl.sum()),
        "final_bank": float(path[-1]) if len(path) else 1_000.0,
        "win_rate_pct": float((pnl > 0).mean() * 100),
        "average_pnl_usd": float(pnl.mean()),
        "profit_factor": positive / negative if negative else None,
        "max_drawdown_pct": float(drawdown.max() * 100) if len(drawdown) else 0.0,
        "median_entry_spread_usd": float(frame["ctrader_entry_spread"].median()),
        "median_exit_spread_usd": float(frame["ctrader_exit_spread"].median()),
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    candidate_files = [
        MODEL / "june_selected_trades.parquet",
        MODEL / "july_selected_trades.parquet",
    ]
    candidates = hour_filter(pl.concat([pl.read_parquet(p) for p in candidate_files]))
    candidates.write_parquet(OUTPUT / "selected_trades.parquet")

    exact_files = [
        MODEL / "ctrader_june" / "ctrader_trades.parquet",
        MODEL / "ctrader" / "ctrader_trades.parquet",
    ]
    exact = hour_filter(pl.concat([pl.read_parquet(p) for p in exact_files]))
    exact.write_parquet(OUTPUT / "ctrader_trades.parquet")
    report = {
        "policy": {
            "instrument": "cTrader XAUUSD",
            "size_lots": 0.01,
            "signal": "5-minute CME GC VWAP armed event plus XGBoost expected-PnL score",
            "entry": "first eligible minute boundary, retrace >= 1 GC tick, score >= -0.07151313793438445",
            "direction": "VWAP above mid = long; VWAP below mid = short",
            "exit": "fixed 120 seconds",
            "allowed_utc_hours": "00:00 through 15:59",
            "execution": "long ask->bid; short bid->ask; real historical cTrader spread",
            "commission": (
                "$25 per $1m notional per side from account symbol metadata; "
                "calculated from each execution price"
            ),
            "position_limit": "one position at a time",
        },
        "overall": metrics(exact),
        "splits": {
            split: metrics(exact.filter(pl.col("split") == split))
            for split in exact["split"].unique().sort().to_list()
        },
        "cost_stress": [],
        "latency_stress": {},
    }
    base = exact["ctrader_net_pnl_usd"].to_numpy().astype(np.float64)
    for extra_roundtrip in (0.08, 0.20, 0.40, 0.60, 1.00):
        stressed = base - extra_roundtrip
        positive = float(stressed[stressed > 0].sum())
        negative = float(-stressed[stressed < 0].sum())
        report["cost_stress"].append(
            {
                "extra_roundtrip_cost_usd": extra_roundtrip,
                "net_pnl_usd": float(stressed.sum()),
                "profit_factor": positive / negative if negative else None,
            }
        )
    for latency_ms in (1_000, 2_000, 5_000):
        latency_dir = OUTPUT / f"latency_{latency_ms}ms"
        latency_path = latency_dir / "ctrader_trades.parquet"
        latency_exact = keep_non_overlapping_positions(pl.read_parquet(latency_path))
        latency_exact.write_parquet(latency_path)
        latency_report = {
            "overall": metrics(latency_exact),
            "splits": {
                split: metrics(latency_exact.filter(pl.col("split") == split))
                for split in latency_exact["split"].unique().sort().to_list()
            },
        }
        report["latency_stress"][f"{latency_ms}ms"] = latency_report
        (latency_dir / "ctrader_metrics.json").write_text(
            json.dumps(latency_report, indent=2), encoding="utf-8"
        )
    (OUTPUT / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
