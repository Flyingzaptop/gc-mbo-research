from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from gc_mbo.ctrader_costs import usd_per_million_round_trip_commission


def split_stats(frame: pl.DataFrame) -> dict:
    pnl = frame["ctrader_net_pnl_usd"].to_numpy().astype(np.float64)
    positive = float(pnl[pnl > 0].sum())
    negative = float(-pnl[pnl < 0].sum())
    return {
        "trades": len(pnl),
        "net_pnl_usd": float(pnl.sum()),
        "final_bank": float(1_000.0 + pnl.sum()),
        "win_rate_pct": float((pnl > 0).mean() * 100.0),
        "average_pnl_usd": float(pnl.mean()),
        "profit_factor": positive / negative if negative else None,
        "median_entry_spread_usd": float(frame["ctrader_entry_spread"].median()),
        "median_exit_spread_usd": float(frame["ctrader_exit_spread"].median()),
        "max_quote_age_ms": int(
            frame.select(
                pl.max_horizontal(
                    "entry_bid_age_ms",
                    "entry_ask_age_ms",
                    "exit_bid_age_ms",
                    "exit_ask_age_ms",
                ).max()
            ).item()
        ),
    }


def reprice(path: Path, rate: float, position_units: float) -> None:
    frame = pl.read_parquet(path)
    required = {"direction", "ctrader_entry_px", "ctrader_exit_px"}
    if not required.issubset(frame.columns):
        return
    entry = frame["ctrader_entry_px"].to_numpy().astype(np.float64)
    exit_ = frame["ctrader_exit_px"].to_numpy().astype(np.float64)
    direction = frame["direction"].to_numpy().astype(np.float64)
    gross = direction * (exit_ - entry) * position_units
    commission = usd_per_million_round_trip_commission(
        entry,
        exit_,
        quantity_units=position_units,
        rate_usd_per_million=rate,
    )
    frame = frame.with_columns(
        pl.Series("ctrader_gross_pnl_usd", gross),
        pl.Series("ctrader_commission_usd", commission),
        pl.Series("ctrader_net_pnl_usd", gross - commission),
    )
    frame.write_parquet(path)

    metrics_path = path.with_name("ctrader_metrics.json")
    if metrics_path.exists():
        report = json.loads(metrics_path.read_text(encoding="utf-8"))
        report.pop("round_trip_commission_usd", None)
        report["commission_type"] = "USD_PER_MILLION_USD"
        report["commission_rate_usd_per_million_per_side"] = rate
        report["position_units"] = position_units
        report["splits"] = {
            split: split_stats(frame.filter(pl.col("split") == split))
            for split in frame["split"].unique().sort().to_list()
        }
        metrics_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--rate-usd-per-million", type=float, default=25.0)
    parser.add_argument("--position-units", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = sorted(
        {
            path
            for root in args.roots
            for path in (
                [root]
                if root.is_file()
                else root.rglob("ctrader_trades.parquet")
            )
        }
    )
    for path in paths:
        reprice(path, args.rate_usd_per_million, args.position_units)
    print(f"repriced={len(paths)} rate={args.rate_usd_per_million} units={args.position_units}")


if __name__ == "__main__":
    main()
