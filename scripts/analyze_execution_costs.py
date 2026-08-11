from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl


ROOT = Path(__file__).resolve().parents[1]
TRADES = ROOT / "artifacts/models/high_confidence_v1/exit_60s/ctrader_trades.parquet"
OUTPUT = ROOT / "artifacts/reports/execution_costs.json"


def summary(values: np.ndarray) -> dict:
    return {
        "min": float(values.min()),
        "median": float(np.median(values)),
        "max": float(values.max()),
    }


def main() -> None:
    frame = pl.read_parquet(TRADES)
    entry_bid = frame["ctrader_entry_bid"].to_numpy()
    entry_ask = frame["ctrader_entry_ask"].to_numpy()
    spread = entry_ask - entry_bid
    immediate_commission = (entry_ask + entry_bid) * 25.0 / 1_000_000.0
    report = {
        "position": "0.01 lot = 1 oz",
        "commission": "$25 per $1m notional per side",
        "trades": frame.height,
        "entry_spread_usd": summary(spread),
        "actual_trade_roundtrip_commission_usd": summary(
            frame["ctrader_commission_usd"].to_numpy()
        ),
        "hypothetical_immediate_open_close_cost_usd": summary(
            spread + immediate_commission
        ),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
