from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "artifacts/models/long_only_xgb_v1"
SCENARIOS = {
    "base": "exit_60s",
    "latency_1000ms": "exit_60s_latency_1000ms",
    "latency_2000ms": "exit_60s_latency_2000ms",
    "latency_5000ms": "exit_60s_latency_5000ms",
}


def stats(frame: pl.DataFrame) -> dict:
    pnl = frame["ctrader_net_pnl_usd"].to_numpy().astype(np.float64)
    bank = 1_000.0 + np.cumsum(pnl)
    peaks = np.maximum.accumulate(np.r_[1_000.0, bank])[:-1]
    negative = float(-pnl[pnl < 0].sum())
    return {
        "trades": len(pnl),
        "net_pnl_usd": float(pnl.sum()),
        "win_rate_pct": float((pnl > 0).mean() * 100.0),
        "profit_factor": float(pnl[pnl > 0].sum() / negative) if negative else None,
        "max_drawdown_pct": float(
            np.max(np.maximum((peaks - bank) / peaks, 0.0)) * 100.0
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--minimum-wait-seconds", type=float, default=30.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.minimum_wait_seconds < 0:
        raise ValueError("minimum wait cannot be negative")
    label = f"long_only_wait{int(args.minimum_wait_seconds)}_xgb_v1"
    output = ROOT / "artifacts/models" / label
    report = {
        "policy": (
            "XGBoost long-only; consume/skip an episode when its first threshold "
            "crossing occurs before the wait floor"
        ),
        "minimum_armed_wait_seconds": args.minimum_wait_seconds,
        "exit_seconds": 60,
        "scenarios": {},
    }
    for scenario, directory in SCENARIOS.items():
        frame = (
            pl.read_parquet(SOURCE / directory / "ctrader_trades.parquet")
            .filter(pl.col("armed_wait_seconds") >= args.minimum_wait_seconds)
            .sort("entry_ts")
        )
        target = output / directory
        target.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(target / "ctrader_trades.parquet")
        report["scenarios"][scenario] = {
            "overall": stats(frame),
            "splits": {
                split: stats(frame.filter(pl.col("split") == split))
                for split in frame["split"].unique().sort().to_list()
            },
        }
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
