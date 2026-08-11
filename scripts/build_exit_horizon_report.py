from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl


ROOT = Path(__file__).resolve().parents[1]
POLICIES = ("long_only_xgb_v1", "high_confidence_v1", "lstm_vote2_xgb_v1")
SCENARIOS = {
    "base": "exit_60s",
    "latency_1000ms": "exit_60s_latency_1000ms",
    "latency_2000ms": "exit_60s_latency_2000ms",
    "latency_5000ms": "exit_60s_latency_5000ms",
}


def stats(frame: pl.DataFrame) -> dict:
    pnl = frame["ctrader_net_pnl_usd"].to_numpy().astype(np.float64)
    path = 1_000.0 + np.cumsum(pnl)
    peak = np.maximum.accumulate(np.r_[1_000.0, path])[:-1]
    positive = pnl[pnl > 0].sum()
    negative = -pnl[pnl < 0].sum()
    return {
        "trades": len(pnl),
        "net_pnl_usd": float(pnl.sum()),
        "final_bank": float(path[-1]),
        "win_rate_pct": float((pnl > 0).mean() * 100),
        "profit_factor": float(positive / negative) if negative else None,
        "max_drawdown_pct": float(np.max(np.maximum((peak - path) / peak, 0)) * 100),
    }


def main() -> None:
    for policy in POLICIES:
        root = ROOT / "artifacts/models" / policy
        report = {
            "exit_seconds": 60,
            "execution": (
                "real cTrader BID/ASK plus exact account commission of $25 per "
                "$1m notional per side; 0.01 lot = 1 oz; one position at a time"
            ),
            "scenarios": {},
            "cost_stress": [],
        }
        for name, directory in SCENARIOS.items():
            frame = pl.read_parquet(root / directory / "ctrader_trades.parquet").sort("entry_ts")
            report["scenarios"][name] = {
                "overall": stats(frame),
                "splits": {
                    split: stats(frame.filter(pl.col("split") == split))
                    for split in frame["split"].unique().sort().to_list()
                },
            }
            if name == "base":
                base_pnl = frame["ctrader_net_pnl_usd"].to_numpy().astype(np.float64)
                for extra in (0.08, 0.20, 0.40, 0.60, 1.00):
                    stressed = base_pnl - extra
                    positive = stressed[stressed > 0].sum()
                    negative = -stressed[stressed < 0].sum()
                    report["cost_stress"].append(
                        {
                            "extra_roundtrip_cost_usd": extra,
                            "net_pnl_usd": float(stressed.sum()),
                            "profit_factor": float(positive / negative) if negative else None,
                        }
                    )
        output = root / "exit_60s_metrics.json"
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"wrote {output}")


if __name__ == "__main__":
    main()
