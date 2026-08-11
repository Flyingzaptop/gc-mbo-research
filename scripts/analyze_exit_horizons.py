from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl


ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "artifacts/models/high_confidence_v1"
OUTPUT = POLICY / "horizon_sweep/metrics.json"
PATHS = {
    15: POLICY / "horizon_sweep/15s/ctrader_trades.parquet",
    30: POLICY / "horizon_sweep/30s/ctrader_trades.parquet",
    45: POLICY / "horizon_sweep/45s/ctrader_trades.parquet",
    60: POLICY / "exit_60s/ctrader_trades.parquet",
    90: POLICY / "horizon_sweep/90s/ctrader_trades.parquet",
    120: POLICY / "ctrader_trades.parquet",
}


def stats(frame: pl.DataFrame) -> dict:
    pnl = frame.sort("entry_ts")["ctrader_net_pnl_usd"].to_numpy().astype(np.float64)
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


def main() -> None:
    horizons = {}
    joined: pl.DataFrame | None = None
    for seconds, path in PATHS.items():
        frame = pl.read_parquet(path)
        horizons[str(seconds)] = {
            "overall": stats(frame),
            "splits": {
                split: stats(frame.filter(pl.col("split") == split))
                for split in frame["split"].unique().sort().to_list()
            },
        }
        current = frame.select(
            "entry_ts",
            (pl.col("ctrader_net_pnl_usd") > 0).alias(f"positive_{seconds}s"),
        )
        joined = current if joined is None else joined.join(current, on="entry_ts")
    assert joined is not None
    positive_columns = [f"positive_{seconds}s" for seconds in PATHS]
    counts = joined.select(
        pl.sum_horizontal(*positive_columns).alias("positive_horizons")
    )["positive_horizons"]
    report = {
        "execution": (
            "historical cTrader BID/ASK, 0.01 lot = 1 oz, exact $25 per $1m "
            "notional commission per side"
        ),
        "warning": (
            "All horizons were inspected on June/July and this comparison is exploratory, "
            "not an untouched lock-box."
        ),
        "selected_seconds": 60,
        "selection_reason": (
            "60s ties the best win rate (85.71%) while having far lower drawdown than "
            "90s/120s and remains positive under latency stress."
        ),
        "entry_consistency": {
            "positive_at_all_6_horizons": int((counts == 6).sum()),
            "positive_at_at_least_5_of_6_horizons": int((counts >= 5).sum()),
            "positive_at_at_least_4_of_6_horizons": int((counts >= 4).sum()),
            "trades": len(counts),
        },
        "horizons": horizons,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
